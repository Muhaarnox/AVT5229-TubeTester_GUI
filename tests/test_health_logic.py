"""Unit tests for Tube Health core logic."""

import dataclasses
from contextlib import contextmanager
from typing import Any, Callable, Iterator, List, Optional, Tuple
from unittest.mock import patch

import pytest

from lm19 import health as H
from lm19 import health_tester as T
from lm19.config import LampConfig, LampRange
from lm19.health import run_health_test
from lm19.health_emission import _run_emission, _run_stabilized_ia80, _settles_within_s
from lm19.health_index import (
    Measured,
    ReferenceValues,
    _clamp_score,
    _compute_scores,
    _extract_refs,
    _safe_pct,
    _verdict,
    _weighted_index,
)
from lm19.health_srk import Slopes, _restore_op, _run_srk_phase, _Sweeps
from lm19.health_targets import (
    CENTER_OF_THE_PLAN,
    CENTER_SHIFTED,
    HealthTargets,
    _build_ug1_sweep,
    clamp_delta_ua,
    clamp_delta_ug1,
    clamp_delta_ug2,
    compute_shifted_r_center,
    compute_shifted_sg2_center,
    srk_steps,
)
from lm19.health_tester import (
    HealthRun,
    _raise_on_hw_error,
    _ramp_ug1_to_op,
    _rises_under_the_lock,
    _setup_op,
)
from lm19.analysis import (
    noise_of_a_current,
    compute_srk_direct, estimate_srk_uncertainty,
)
from lm19.protocol import (
    IA_NOISE_200MA, IA_NOISE_SHARE,
    decode_ug1,
    encode_ug1,
    decode_ig2,
    decode_ih,
    decode_uh,
    ERR_OVERIA,
    ERR_OVERIG,
    ERR_OVERIH,
    ERR_OVERTE,
)
from lm19.calibration import CalibrationData
from lm19.scan.exceptions import HealthProtectionError
from tests.scan_test_helpers import _make_cal
from tests._fake_device import snapshot_from_params
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    VERDICT_GOOD,
    VERDICT_NA,
    VERDICT_REPLACE,
    VERDICT_STRONG,
    VERDICT_WEAK,
)
from lm19.health_events import HEALTH_EVENT_UH80_STABILIZING
from lm19.health_refs import REFERENCE_SOURCE_DATASHEET
from lm19.app_config import AppConfig
from tests._health_rig import FakeClient, a_run, health_config, health_lamp, set_to

pytestmark = pytest.mark.usefixtures("no_waiting")


@pytest.mark.smoke
@pytest.mark.usefixtures("no_waiting")
class TestRunHealthTest:
    """End-to-end smoke tests for run_health_test()."""

    def test_without_emission_renormalizes_weights(self):
        """Without the emission step its weight goes, and the index is
        the mean of the other scores by their weights renormalized."""
        client = FakeClient()
        cfg = health_config()
        lamp = health_lamp(TOPOLOGY_TRIODE)

        m = run_health_test(
            client=client,
            lamp=lamp,
            cfg=cfg,
            calibration=CalibrationData(),
            lamp_id="L1",
            name="test",
            reference_mode=REFERENCE_SOURCE_DATASHEET,
            reference={"reference": {"ia": lamp.ia, "s": lamp.s,
                                     "r": lamp.r, "k": lamp.k}},
            emission_enabled=False,
            warmup_s=lamp.warmup_s,
            measurement_plan={
                "srk": {"delta_ua": 25, "delta_ug1": 0.84, "points": 5, "repeats": 3},
            },
        )

        health = m["health"]
        assert health["emission_enabled"] is False
        assert health["metrics"]["emission_ratio"] is None
        metrics = health["metrics"]
        ia_score = (metrics["ia_pct"] if metrics.get("ia_plan_pct") is None
                    else metrics["ia_plan_pct"])
        parts = [(ia_score, cfg.health_weight_ia),
                 (metrics["s_pct"], cfg.health_weight_s),
                 (metrics["rh_score"], cfg.health_weight_rh)]
        parts = [(score, weight) for score, weight in parts if score is not None]
        assert len(parts) >= 2
        expected = (sum(score * weight for score, weight in parts)
                    / sum(weight for _score, weight in parts))
        assert health["index"] == pytest.approx(expected, rel=1e-9)
        assert len(m.get("measurement_points") or []) > 0

    def test_with_emission_produces_ratio(self):
        """The current of this tube falls with its heater, and 80 % of 6.3 V
        are 5.0 on the wire."""
        client = FakeClient()
        cfg = health_config()
        lamp = health_lamp(TOPOLOGY_PENTODE)

        m = run_health_test(
            client=client,
            lamp=lamp,
            cfg=cfg,
            calibration=CalibrationData(),
            lamp_id="L2",
            name="test2",
            reference_mode=REFERENCE_SOURCE_DATASHEET,
            reference=None,
            emission_enabled=True,
            warmup_s=lamp.warmup_s,
            measurement_plan={
                "srk": {"delta_ua": 25, "delta_ug1": 0.84, "points": 5, "repeats": 3},
            },
        )

        assert m["health"]["metrics"]["emission_ratio"] == pytest.approx(5.0 / 6.3, abs=0.001)
        assert "uh80_stabilization" in m["health"]["raw"]
        assert m["health"]["raw"]["uh80_stabilization"]["t_max_s"] is not None
        assert any(p.get("step") == "emission_80" for p in (m.get("measurement_points") or []))

    def test_conditions_have_nominal_uh_and_ih(self):
        """conditions carries the NOMINAL heater for BOTH channels (ih was
        previously missing — only uh was stored). The ACTUAL applied heater is
        NOT duplicated into conditions; it is preserved in the OP measurement
        point, so a stuck-reduced heater is detectable as
        measurement_points[op]["uh"] != conditions["uh"]."""
        client = FakeClient()
        cfg = health_config()
        lamp = health_lamp(TOPOLOGY_TRIODE)
        m = run_health_test(
            client=client, lamp=lamp, cfg=cfg, calibration=CalibrationData(),
            lamp_id="LC", name="cond", reference_mode=REFERENCE_SOURCE_DATASHEET, reference=None,
            emission_enabled=False, warmup_s=lamp.warmup_s,
            measurement_plan={
                "srk": {"delta_ua": 25, "delta_ug1": 0.84, "points": 5, "repeats": 3},
            },
        )
        cond = m["conditions"]
        assert "uh" in cond and "ih" in cond                       # nominal, both channels
        assert "uh_actual" not in cond and "ih_actual" not in cond  # not duplicated
        # The actual OP heater IS preserved in the OP measurement point — the
        # OP point is dict(point_op, step="op"), so point_op's uh/ih are copied.
        op_pt = next(p for p in (m.get("measurement_points") or [])
                     if p.get("step") == "op")
        assert "uh" in op_pt and isinstance(op_pt["uh"], (int, float))
        assert "ih" in op_pt and isinstance(op_pt["ih"], (int, float))

    def test_computes_rk_without_last_srk(self):
        """S and R are those of the tube in the device, and K their product."""
        client = FakeClient()
        cfg = health_config()
        lamp = health_lamp(TOPOLOGY_PENTODE)

        m = run_health_test(
            client=client,
            lamp=lamp,
            cfg=cfg,
            calibration=CalibrationData(),
            lamp_id="L3",
            name="test3",
            reference_mode=REFERENCE_SOURCE_DATASHEET,
            reference=None,
            emission_enabled=False,
            warmup_s=lamp.warmup_s,
            measurement_plan={
                "srk": {"delta_ua": 25, "delta_ug1": 0.84, "points": 7, "repeats": 3},
            },
        )

        # (R: a hundredth of a milliampere in the 1.3 its two points differ by)
        assert m["srk"]["s"] == pytest.approx(11.3, rel=0.001)
        assert m["srk"]["r"] == pytest.approx(38.0, rel=0.01)
        assert m["srk"]["k"] == pytest.approx(11.3 * 38.0, rel=0.01)


# ── Pure helpers in lm19.health ──────────────────────────────────────

@pytest.mark.parametrize("value, ref, pct", [
    (50.0, 100.0, 50.0), (120.0, 100.0, 120.0),
    (None, 100.0, None), (50.0, None, None), (50.0, 0.0, None),
], ids=["a share", "more than the reference", "no reading", "no reference",
        "a reference of nothing"])
def test_a_reading_in_percent_of_its_reference(value, ref, pct):
    assert _safe_pct(value, ref) == (None if pct is None else pytest.approx(pct))


@pytest.mark.parametrize("score, limits, held", [
    (80.0, {}, 80.0), (-5.0, {}, 0.0), (200.0, {}, 130.0),
    (200.0, {"max_pct": 150.0}, 150.0), (None, {}, None),
], ids=["within", "below nothing", "over the ceiling", "over a ceiling given",
        "none"])
def test_a_score_is_held_between_nothing_and_the_ceiling(score, limits, held):
    assert _clamp_score(score, **limits) == (None if held is None
                                             else pytest.approx(held))


class TestWeightedIndex:
    def test_simple(self):
        metrics = {"ia": 100.0, "s": 80.0}
        weights = {"ia": 0.5, "s": 0.5}
        assert _weighted_index(metrics, weights, False) == pytest.approx(90.0)

    def test_renormalize_missing(self):
        metrics = {"ia": 100.0, "s": None}
        weights = {"ia": 0.5, "s": 0.5}
        assert _weighted_index(metrics, weights, True) == pytest.approx(100.0)

    def test_all_none(self):
        metrics = {"ia": None, "s": None}
        weights = {"ia": 0.5, "s": 0.5}
        assert _weighted_index(metrics, weights, False) is None


class TestVerdict:
    """The verdict of an index at both sides of each threshold of the
    config: a threshold reached gives the verdict above it."""

    @staticmethod
    def _ladder(cfg):
        return [(cfg.health_verdict_strong_min, VERDICT_STRONG, VERDICT_GOOD),
                (cfg.health_verdict_good_min, VERDICT_GOOD, VERDICT_WEAK),
                (cfg.health_verdict_weak_min, VERDICT_WEAK, VERDICT_REPLACE)]

    def test_each_threshold_from_both_sides(self):
        cfg = health_config()
        for threshold, at, below in self._ladder(cfg):
            assert _verdict(threshold, cfg) == at, threshold
            assert _verdict(threshold - 1e-6, cfg) == below, threshold

    def test_the_thresholds_are_those_of_the_config(self):
        cfg = health_config(health_verdict_strong_min=95.0, health_verdict_good_min=85.0,
                            health_verdict_weak_min=65.0)
        for threshold, at, below in self._ladder(cfg):
            assert _verdict(threshold, cfg) == at, threshold
            assert _verdict(threshold - 1e-6, cfg) == below, threshold

    def test_the_ends_of_the_scale(self):
        cfg = health_config()
        assert _verdict(100.0, cfg) == VERDICT_STRONG
        assert _verdict(0.0, cfg) == VERDICT_REPLACE

    def test_none(self):
        assert _verdict(None, health_config()) == VERDICT_NA


class TestUg2ForUa:
    """Where the screen stands with the anode at another voltage than that of
    the plan."""

    def test_triode(self):
        lamp = health_lamp(TOPOLOGY_TRIODE)
        assert set_to(lamp, 250.0, -7.3, 100.0).screen_at(200.0) == 0.0

    def test_pentode_fixed(self):
        lamp = health_lamp(TOPOLOGY_PENTODE)
        assert set_to(lamp, 230.0, -7.3, 250.0).screen_at(200.0) == 250.0

    def test_pentode_track(self):
        lamp = health_lamp(TOPOLOGY_PENTODE)
        assert set_to(lamp, 230.0, -7.3, 250.0, ug2_track_ua=True, ug2_offset=10.0).screen_at(200.0) == 210.0

    def test_pentode_track_clamp_zero(self):
        lamp = health_lamp(TOPOLOGY_PENTODE)
        targets = set_to(lamp, 5.0, -7.3, 250.0, ug2_track_ua=True, ug2_offset=-20.0)
        assert targets.screen_at(5.0) == targets.target_ug2 == 0.0


class TestExtractRefs:
    def test_from_lamp_defaults(self):
        lamp = health_lamp(TOPOLOGY_PENTODE)
        refs = _extract_refs(None, lamp)
        assert refs.ia is None
        assert refs.s is None
        assert refs.rh == pytest.approx(lamp.uh / lamp.ih)
        assert refs.screen_ratio == pytest.approx(lamp.ig2 / lamp.ia)

    def test_from_reference_dict(self):
        lamp = health_lamp(TOPOLOGY_PENTODE)
        ref = {"reference": {"ia": 50.0, "s": 12.0, "r": 35.0, "k": 20.0}}
        refs = _extract_refs(ref, lamp)
        assert refs.ia == pytest.approx(50.0)
        assert refs.s == pytest.approx(12.0)
        assert refs.r == pytest.approx(35.0)


class TestBuildUg1Sweep:
    def test_basic_2_point(self):
        sweep = _build_ug1_sweep(-5.0, 0.5, 2)
        assert len(sweep) == 2
        assert sweep[0] == pytest.approx(-5.5)
        assert sweep[1] == pytest.approx(-4.5)

    def test_multi_point_excludes_op(self):
        assert _build_ug1_sweep(-5.0, 1.0, 5) == [-6.0, -5.5, -4.5, -4.0]

    def test_n_ug1_3_gives_2_points(self):
        sweep = _build_ug1_sweep(-5.0, 1.0, 3)
        assert len(sweep) == 2


class TestComputeSrkDirect:
    def test_linear_data(self):
        s_ug1 = [-6.0, -5.0, -4.0]
        s_ia = [10.0, 12.0, 14.0]
        r_ua = [190.0, 210.0]
        r_ia = [9.5, 10.5]
        s, r, k = compute_srk_direct(s_ug1, s_ia, r_ua, r_ia)
        assert s == pytest.approx(2.0)
        assert r == pytest.approx(20.0)
        assert k == pytest.approx(40.0)

    def test_insufficient_r_data(self):
        s, r, k = compute_srk_direct([-5.0, -4.0], [10.0, 12.0], [200.0], [10.0])
        assert s is not None
        assert r is None
        assert k is None

    def test_one_reading_of_the_grid_gives_no_s(self):
        s, r, k = compute_srk_direct([-5.0], [10.0], [190.0, 210.0], [9.5, 10.5])
        assert s is None
        assert r == pytest.approx(20.0)
        assert k is None


class TestEstimateSrkUncertainty:
    def test_a_large_current_has_a_noise_of_its_own(self):
        """A share of the current, over that of the instrument: R of a KT88 at
        155 mA was given within 9 %, and five tests of it were 9 to 40 % off."""
        assert noise_of_a_current(10.0) == noise_of_a_current(0.0) == IA_NOISE_200MA
        assert noise_of_a_current(155.0) == pytest.approx(155.0 * IA_NOISE_SHARE)
        assert noise_of_a_current(155.0) > 4.0 * IA_NOISE_200MA
        small, large = (estimate_srk_uncertainty(20.0, 38.0, 25.0, 0.8, 5, sigma_ia=noise_of_a_current(ia))["r_rel"]
                        for ia in (10.0, 155.0))
        assert 0.03 < small < 0.06 and 0.10 < large < 0.20

    def test_returns_all_keys(self):
        unc = estimate_srk_uncertainty(2.0, 20.0, 25.0, 0.8, 5)
        assert "s_rel" in unc
        assert "r_rel" in unc
        assert "k_rel" in unc
        assert all(v is not None and v > 0 for v in unc.values())

    def test_more_repeats_lower_error(self):
        unc5 = estimate_srk_uncertainty(2.0, 20.0, 25.0, 0.8, 5)
        unc50 = estimate_srk_uncertainty(2.0, 20.0, 25.0, 0.8, 50)
        assert unc50["s_rel"] < unc5["s_rel"]
        assert unc50["r_rel"] < unc5["r_rel"]

    def test_none_s(self):
        unc = estimate_srk_uncertainty(None, 20.0, 25.0, 0.8)
        assert unc["s_rel"] is None
        assert unc["r_rel"] is not None
        assert unc["k_rel"] is None


class TestComputeScores:
    def test_all_matching_refs(self):
        lamp = health_lamp(TOPOLOGY_PENTODE)
        cfg = health_config()
        point_op = {"ia": 48.0, "ig2": 5.5, "uh": 6.3, "ih": 0.76}
        refs = ReferenceValues(ia=48.0, s=11.0, r=40.0, k=19.0,
                               rh=6.3 / 0.76, screen_ratio=5.5 / 48.0)
        scores = _compute_scores(
            Measured(ia_op=48.0, s=11.0, r=40.0, k=19.0, point_op=point_op),
            refs, lamp, cfg, emission_enabled=False)
        assert scores.ia_pct == pytest.approx(100.0)
        assert scores.s_pct == pytest.approx(100.0)
        assert scores.r_pct == pytest.approx(100.0)
        assert scores.verdict == VERDICT_STRONG

    def test_srk_uncertainty_in_result(self):
        """The uncertainties of a run: K's is that of S and R together,
        and with steps of 25 V and 0.84 V each is a few percent."""
        client = FakeClient()
        cfg = health_config()
        lamp = health_lamp(TOPOLOGY_TRIODE)
        m = run_health_test(
            client=client, lamp=lamp, cfg=cfg,
            calibration=CalibrationData(),
            lamp_id="L4", name="unc_test", reference_mode=REFERENCE_SOURCE_DATASHEET,
            emission_enabled=False, warmup_s=60,
            measurement_plan={"srk": {"delta_ua": 25, "delta_ug1": 0.84, "points": 5, "repeats": 3}},
        )
        unc = m["srk"]["uncertainty"]
        s_rel, r_rel, k_rel = unc["s_rel"], unc["r_rel"], unc["k_rel"]
        assert 0.0 < s_rel < 0.2 and 0.0 < r_rel < 0.2
        assert k_rel == pytest.approx((s_rel ** 2 + r_rel ** 2) ** 0.5, rel=1e-9)


class TestTheStepsOfATest:
    """A step around the operating point is held between the least and the
    largest of its electrode and stands on the step of its supply; the
    limits of the config go before those of the program."""

    @pytest.mark.parametrize("clamp, asked, limits, step", [
        (clamp_delta_ua, 25.0, {}, 25.0),
        (clamp_delta_ua, 3.0, {}, 10.0),
        (clamp_delta_ua, 80.0, {}, 50.0),
        (clamp_delta_ua, 12.3, {}, 12.0),
        (clamp_delta_ua, 3.0, {"min_v": 5.0}, 5.0),
        (clamp_delta_ua, 40.0, {"max_v": 30.0}, 30.0),
        (clamp_delta_ug1, 1.0, {}, 1.0),
        (clamp_delta_ug1, 5.0, {}, 2.0),
        (clamp_delta_ug1, 0.73, {}, 0.72),
        (clamp_delta_ug1, 0.31, {"min_v": 0.2, "max_v": 1.0}, 0.32),
        (clamp_delta_ug2, 13.0, {}, 13.0),
        (clamp_delta_ug2, 2.0, {}, 5.0),
        (clamp_delta_ug2, 80.0, {}, 50.0),
        (clamp_delta_ug2, 2.0, {"min_v": 3.0}, 3.0),
    ], ids=["Ua as asked", "Ua the least", "Ua the largest", "Ua on its step",
            "Ua the least of the config", "Ua the largest of the config",
            "Ug1 as asked", "Ug1 the largest", "Ug1 on its step", "Ug1 within the config",
            "Ug2 as asked", "Ug2 the least", "Ug2 the largest",
            "Ug2 the least of the config"])
    def test_a_step(self, clamp, asked, limits, step):
        assert clamp(asked, **limits) == pytest.approx(step)

    def test_the_least_step_of_the_grid(self):
        """Half a volt lies between two steps of 0.04 V: the step is one of
        the two."""
        step = clamp_delta_ug1(0.05)
        assert step == pytest.approx(0.48) or step == pytest.approx(0.52)


class TestComputeShiftedRCenter:
    def test_no_shift_needed(self):
        center, method = compute_shifted_r_center(250.0, 25.0)
        assert center == 250.0
        assert method == CENTER_OF_THE_PLAN

    def test_shift_needed_upper_exceeds(self):
        center, method = compute_shifted_r_center(285.0, 29.0, ua_max=300.0)
        assert method == CENTER_SHIFTED
        assert center == 271.0
        assert center + 29.0 <= 300.0
        assert center - 29.0 >= 0.0

    def test_shift_near_max(self):
        center, method = compute_shifted_r_center(295.0, 15.0, ua_max=300.0)
        assert method == CENTER_SHIFTED
        assert center == 285.0
        assert center + 15.0 <= 300.0

    def test_no_shift_exact_fit(self):
        center, method = compute_shifted_r_center(275.0, 25.0, ua_max=300.0)
        assert center == 275.0
        assert method == CENTER_OF_THE_PLAN

    def test_shift_clamps_to_delta(self):
        center, method = compute_shifted_r_center(5.0, 25.0, ua_max=300.0)
        assert center >= 25.0
        assert center - 25.0 >= 0.0


class TestComputeShiftedSg2Center:
    def test_no_shift_needed(self):
        center, method = compute_shifted_sg2_center(250.0, 13.0)
        assert center == 250.0
        assert method == CENTER_OF_THE_PLAN

    def test_shift_needed(self):
        center, method = compute_shifted_sg2_center(295.0, 15.0, ug2_max=300.0)
        assert method == CENTER_SHIFTED
        assert center + 15.0 <= 300.0


class TestHealthResultContainsRMethod:
    def test_central_method_recorded(self):
        """The plan point leaves room for the anode step under the
        instrument: R is read around the plan point itself."""
        client = FakeClient()
        cfg = health_config()
        lamp = health_lamp(TOPOLOGY_TRIODE)
        m = run_health_test(
            client=client, lamp=lamp, cfg=cfg,
            calibration=CalibrationData(),
            lamp_id="L5", name="method_test", reference_mode=REFERENCE_SOURCE_DATASHEET,
            emission_enabled=False, warmup_s=60,
            measurement_plan={"srk": {"delta_ua": 25, "delta_ug1": 0.84, "points": 5, "repeats": 3}},
        )
        srk_plan = m["measurement_plan"]["srk"]
        assert srk_plan["r_method"] == CENTER_OF_THE_PLAN
        assert srk_plan["r_center"] == lamp.ua


# ── a tube near the limits of the device ─────────────────────────────

def _lamp_near_limit():
    """Lamp near device limit: Ua=292, Ug2=295 — each plus the step a plan
    without steps takes (5 % of the anode, 5 % of the screen) is over the
    300 V of the device, so both phases shift.

    Ug1=-8 (not -20) so the fake client model produces non-zero Ia.
    """
    return LampConfig(
        tube_type="6F6S", socket="A", anodes=1, warmup_s=120,
        topology=TOPOLOGY_PENTODE,
        uh=6.3, ih=0.7, ug1=-8.0, ua=292.0, ia=38.0,
        ug2=295.0, ig2=7.0, s=2.55, r=50.0, k=0.0,
        ranges={"ua": LampRange(0, 300, 10), "ug1": LampRange(-24, 0, 1),
                "ug2": LampRange(0, 300, 10)},
        limits={},
    )


class TestShiftedOpIntegration:
    """run_health_test with lamp near device limit — R-phase uses shifted OP."""

    def test_near_limit_uses_shifted_op(self):
        client = FakeClient()
        lamp = _lamp_near_limit()
        m = run_health_test(
            client=client, lamp=lamp, cfg=health_config(),
            calibration=CalibrationData(),
            lamp_id="SH1", name="shifted", reference_mode=REFERENCE_SOURCE_DATASHEET,
            emission_enabled=False, warmup_s=60,
            measurement_plan={"srk": {"points": 5, "repeats": 3}},
        )
        srk = m["measurement_plan"]["srk"]
        assert srk["r_method"] == CENTER_SHIFTED
        assert srk["r_center"] < lamp.ua

    def test_r_phase_points_within_device_limits(self):
        client = FakeClient()
        lamp = _lamp_near_limit()
        m = run_health_test(
            client=client, lamp=lamp, cfg=health_config(),
            calibration=CalibrationData(),
            lamp_id="SH2", name="limits_check", reference_mode=REFERENCE_SOURCE_DATASHEET,
            emission_enabled=False, warmup_s=60,
            measurement_plan={"srk": {"points": 5, "repeats": 3}},
        )
        r_points = [p for p in m["measurement_points"]
                     if p.get("step", "").startswith("srk_r")]
        assert len(r_points) == 2
        for p in r_points:
            assert p["ua"] <= 300.0, f"R-phase point Ua={p['ua']} exceeds 300V"
            assert p["ua"] >= 0.0

    def test_shifted_op_still_produces_valid_srk(self):
        client = FakeClient()
        lamp = _lamp_near_limit()
        m = run_health_test(
            client=client, lamp=lamp, cfg=health_config(),
            calibration=CalibrationData(),
            lamp_id="SH3", name="valid_srk", reference_mode=REFERENCE_SOURCE_DATASHEET,
            emission_enabled=False, warmup_s=60,
            measurement_plan={"srk": {"points": 5, "repeats": 3}},
        )
        srk = m["srk"]
        assert isinstance(srk["s"], (int, float)) and srk["s"] > 0
        assert isinstance(srk["r"], (int, float)) and srk["r"] > 0
        assert isinstance(srk["k"], (int, float))

    def test_pentode_sg2_shifted_when_ug2_near_limit(self):
        client = FakeClient()
        lamp = _lamp_near_limit()
        m = run_health_test(
            client=client, lamp=lamp, cfg=health_config(),
            calibration=CalibrationData(),
            lamp_id="SH4", name="sg2_shifted", reference_mode=REFERENCE_SOURCE_DATASHEET,
            emission_enabled=False, warmup_s=60,
            measurement_plan={"srk": {"points": 5, "repeats": 3}},
        )
        srk = m["measurement_plan"]["srk"]
        assert srk.get('sg2_method') == CENTER_SHIFTED
        # 295 V and the 15 of a step are over the 300 V of the device
        assert [p["ug2"] for p in m["measurement_points"]
                if "sg2" in p.get("step", "")] == [270.0, 300.0]


class TestRaiseOnHwError:
    """An error of the tester ends the test by the name of what tripped."""

    @pytest.mark.parametrize("er", [0, None, False])
    def test_no_flag_is_no_error(self, er):
        """Er with no flag set → nothing is raised (the falsy check)."""
        assert _raise_on_hw_error(er) is None

    @pytest.mark.parametrize("er, named", [
        (ERR_OVERIH, "OC:Ih"), (ERR_OVERIA, "OC:Ia"), (ERR_OVERIG, "OC:Ig2"),
        (ERR_OVERTE, "OT"), (ERR_OVERIA | ERR_OVERIG, "OC:Ia.*OC:Ig2"),
        (0x10, "Er=0x10"),
    ], ids=["heater", "anode", "screen", "heat", "two at once",
            "a flag no one knows"])
    def test_what_tripped_is_named(self, er, named):
        with pytest.raises(RuntimeError, match=named):
            _raise_on_hw_error(er)


# ── the calibration on the way to the operating point ──


class _CalAwareClient(FakeClient):
    """FakeClient + set_param recording + linear hardware error models.

    ``read_cals = {"Ua": (gain, offset)}``: the device PHYSICALLY holds
    the commanded value, but its ADC reading r satisfies
    ``apply_read(r) == physical``, i.e. r = (phys - offset) / gain.
    Only raw==volts channels (Ua, Ug2) are supported by this branch.

    ``ug1_dac_gain != 1.0``: Ug1 DAC error — physical = decoded_cmd *
    ug1_dac_gain; readback encodes the physical value. A SET cal with
    gain = 1/ug1_dac_gain is then the exact feedforward correction.
    """

    def __init__(self, read_cals=None, ug1_dac_gain=1.0):
        super().__init__()
        self.read_cals = read_cals or {}
        self.ug1_dac_gain = ug1_dac_gain
        self.set_calls = []

    def set_param(self, name, value):
        self.set_calls.append((name, int(value)))
        super().set_param(name, value)

    def ug1_raws(self):
        return [v for n, v in self.set_calls if n == "Ug1"]

    def get_param(self, name, real=False):
        # real=False (setpoint readback in the protection check) must stay
        # raw and undistorted — fall through to the plain state lookup.
        if real and name == "Ug1" and self.ug1_dac_gain != 1.0:
            phys = decode_ug1(int(self.state["Ug1"])) * self.ug1_dac_gain
            return int(round(abs(phys) * 100.0))
        if real and name in self.read_cals:
            gain, offset = self.read_cals[name]
            # Real LM19Serial.get_param returns int (raw == volts for
            # Ua/Ug2) — the mock must match the wire interface.
            return int(round((float(self.state[name]) - offset) / gain))
        return super().get_param(name, real=real)


@pytest.mark.usefixtures("no_waiting")
class TestSetupOpCalibrated:
    """_setup_op verifies a setpoint in the physical domain.

    The raw decoded reading compared with the physical target would fail a
    perfectly healthy device whose READ calibration is not the default:
    the adapter returns apply_read(decoded).
    """

    def test_setup_op_passes_with_nondefault_read_cal(self):
        read_gain = 1.02
        # The device stands at 200 V and reads 200/1.02 = 196 V of them:
        # taken as it is, that is four times the tolerance off.
        client = _CalAwareClient(read_cals={"Ua": (read_gain, 0.0)})
        cfg = health_config()
        lamp = health_lamp(TOPOLOGY_TRIODE)
        cal = _make_cal(channel="ua", read_gain=read_gain)
        run = a_run(client, lamp, cfg=cfg, calibration=cal)

        point = _setup_op(run, set_to(lamp, 200.0, -7.3))

        # Caller domain is physical: actual equals the requested target
        # within wire quantization (int raw → ±read_gain/2 ≈ ±0.51 V).
        assert run.stands.ua == pytest.approx(200.0, abs=0.6)
        assert point["ua"] == pytest.approx(200.0, abs=0.6)
        # No SET cal on ua → the raw command stays the plain target
        # (guards against compound READ-into-SET correction).
        ua_raws = [v for n, v in client.set_calls if n == "Ua"]
        assert ua_raws == [200]

    def test_setup_op_pentode_ug2_verify_calibrated(self):
        """Pentode path: the Ug2 verify must also hold with a
        non-default READ cal — same domain rule as Ua."""
        read_gain = 1.02
        client = _CalAwareClient(read_cals={"Ua": (read_gain, 0.0),
                                            "Ug2": (read_gain, 0.0)})
        cfg = health_config()
        lamp = health_lamp(TOPOLOGY_PENTODE)
        cal = _make_cal(channel="ua", read_gain=read_gain)
        cal.set_channel("ug2", "read", read_gain, 0.0)
        run = a_run(client, lamp, cfg=cfg, calibration=cal)

        _setup_op(run, set_to(lamp, 250.0, -7.3, 250.0))

        assert run.stands.ua == pytest.approx(250.0, abs=0.6)
        assert run.stands.ug2 == pytest.approx(250.0, abs=0.6)


@pytest.mark.usefixtures("no_waiting")
class TestTheOrderOfTheOutputsToTheOperatingPoint:
    """The grid is locked before anything else, the anode comes before the
    screen, and the grid opens last, a step at a time: a screen over an
    anode without its voltage takes the current of the cathode, and a grid
    open under the anode puts the tube at its full current at once."""

    @staticmethod
    def _writes(topology, ua, ug2):
        client = _CalAwareClient()
        cfg, lamp = health_config(), health_lamp(topology)
        _setup_op(a_run(client, lamp, cfg=cfg), set_to(lamp, ua, -7.3, ug2))
        return client.set_calls, cfg

    def _the_grid_opens_last(self, steps, cfg):
        assert {name for name, _ in steps} == {"Ug1"}
        bias = [cfg.ug1_after_stop] + [decode_ug1(value) for _, value in steps]
        opened = [later - earlier for earlier, later in zip(bias, bias[1:])]
        assert all(0 < step <= cfg.health_op_ug1_ramp_step_v + 1e-9 for step in opened), opened
        assert bias[-1] == pytest.approx(-7.3, abs=0.01)

    def test_a_pentode(self):
        writes, cfg = self._writes(TOPOLOGY_PENTODE, 250.0, 250.0)
        assert writes[:3] == [("Ug1", encode_ug1(cfg.ug1_after_stop)), ("Ua", 250), ("Ug2", 250)]
        self._the_grid_opens_last(writes[3:], cfg)

    def test_a_triode_has_no_screen_to_set(self):
        writes, cfg = self._writes(TOPOLOGY_TRIODE, 200.0, 0.0)
        assert writes[:2] == [("Ug1", encode_ug1(cfg.ug1_after_stop)), ("Ua", 200)]
        self._the_grid_opens_last(writes[2:], cfg)


@pytest.mark.usefixtures("no_waiting")
class TestRampUg1Feedforward:
    """Ug1 ramp steps: feedforward-corrected commands, raw safe lock."""

    def test_ramp_ug1_steps_are_feedforward_corrected(self):
        set_gain = 1.05
        # DAC is weak by 1/set_gain, so a SET cal with gain=set_gain is the
        # exact correction: commanded raw must be encode_ug1(step * 1.05).
        client = _CalAwareClient(ug1_dac_gain=1.0 / set_gain)
        cfg = health_config(ug1_after_stop=-10.0)
        lamp = health_lamp(TOPOLOGY_TRIODE)
        cal = _make_cal(channel="ug1", set_gain=set_gain)
        # Pre-condition of _ramp_ug1_to_op: Ug1 already at safe lock.
        client.state["Ug1"] = encode_ug1(-10.0)
        run = a_run(client, lamp, ug1=-10.0, cfg=cfg, calibration=cal)

        _ramp_ug1_to_op(run, -6.0)

        steps = [-9.0, -8.0, -7.0, -6.0]
        # Expected raws computed by hand, NOT via cal.apply_set(): that is
        # what the ramp goes through itself.
        expected = [int(round(abs(s * set_gain) * 100.0)) for s in steps]
        assert client.ug1_raws() == expected
        # Bookkeeping stays physical: the tube really sits at -6.0 V.
        assert run.stands.ug1 == pytest.approx(-6.0, abs=5e-7)

    def test_safe_lock_stays_raw(self):
        """Safe-lock restore is RAW.

        apply_set(safe_lock) could clamp/shift the bias toward 0 V =
        maximum anode current — the dangerous direction. The restore after
        a protection trip must keep sending encode_ug1(cfg.ug1_after_stop)
        unmodified, with only the bookkeeping in the physical domain.
        """
        client = _CalAwareClient()
        client.state["Ua"] = 250
        cfg = health_config(ug1_after_stop=-12.0)
        lamp = health_lamp(TOPOLOGY_TRIODE)
        # its limit, 2.7 W, is crossed on the way to the target
        lamp.pa_max = 2.0
        cal = _make_cal(channel="ug1", set_gain=1.05)
        client.state["Ug1"] = encode_ug1(-12.0)
        run = a_run(client, lamp, ua=250.0, ug1=-12.0, cfg=cfg, calibration=cal)

        with pytest.raises(HealthProtectionError):
            _ramp_ug1_to_op(run, -7.3)

        # Last Ug1 command is the safe-lock restore: raw despite SET cal.
        assert client.ug1_raws()[-1] == encode_ug1(-12.0)
        # Bookkeeping is physical (no READ cal on ug1 → identity).
        assert run.stands.ug1 == pytest.approx(-12.0, abs=5e-7)


def _sweeps(lamp: LampConfig, ua: float, ug2: float, delta_ua: float = 10.0, *, stands_at: float = 250.0,
            stop: Optional[Callable[[], bool]] = None) -> Tuple[HealthRun, HealthTargets, _Sweeps]:
    """The phase of S, R and Sg2 of a test at -5 V, its anode at *stands_at*."""
    run = a_run(object(), lamp, ua=stands_at, ug1=-5.0, ug2=ug2, stop=stop)
    targets = set_to(lamp, ua, -5.0, ug2, srk={
        "delta_ua": delta_ua, "delta_ug1": 1.0, "delta_ug2": 10.0, "points": 5, "repeats": 1})
    return run, targets, _Sweeps(run, targets, srk_steps(targets, run.cfg))


@contextmanager
def _settles_noted() -> Iterator[List[Tuple[str, float, Any]]]:
    """Every output that is set comes there at once; noted are its name, where
    it was sent and the stop the settle was handed."""
    noted: List[Tuple[str, float, Any]] = []

    def fake_calibrated(_client, name, target, *_rest, stop=None, **_kw):
        noted.append((name, float(target), stop))
        return float(target)

    pt = {"ua": 250.0, "ug1": -5.0, "ug2": 200.0, "ia": 10.0, "er": 0}
    with patch.object(T, "_set_param_calibrated", side_effect=fake_calibrated), \
         patch.object(T, "_read_measurement_point", side_effect=lambda *_a: dict(pt)), \
         patch("time.sleep"):
        yield noted


class TestHealthSrkSettleThreadsStop:
    """SRK phase settles must thread ``stop`` into ``_set_param_calibrated`` so
    an in-flight multi-second settle (e.g. the Ug1 jump back to OP) is
    cancellable — not only the between-settle ``if stop(): break``.

    A settle without it could not be interrupted and, after an emergency
    zero, would set the voltage again by its verify-retry.
    """

    def _run_and_capture(self, topology, phase, stop):
        _run, _targets, sweeps = _sweeps(health_lamp(topology), 250.0, 200.0, stop=stop)
        with _settles_noted() as noted:
            phase(sweeps)
        return [handed for _name, _target, handed in noted]

    def test_s_phase_threads_stop(self):
        marker = lambda: False
        captured = self._run_and_capture(
            TOPOLOGY_PENTODE, lambda sweeps: sweeps.of_the_grid({"ug1": -5.0, "ia": 10.0}), marker)
        assert captured, "s-phase performed no settle"
        assert all(s is marker for s in captured), "every S-phase Ug1 settle must receive stop"

    def test_r_phase_threads_stop(self):
        marker = lambda: False
        captured = self._run_and_capture(TOPOLOGY_TRIODE, lambda sweeps: sweeps.of_the_anode(), marker)
        assert captured, "r-phase performed no settle"
        assert all(s is marker for s in captured), "every R-phase Ug1/Ua settle must receive stop"

    def test_sg2_phase_threads_stop(self):
        marker = lambda: False
        captured = self._run_and_capture(TOPOLOGY_PENTODE, lambda sweeps: sweeps.of_the_screen(), marker)
        assert captured, "sg2-phase performed no settle"
        assert all(s is marker for s in captured), "every Sg2-phase Ug2 settle must receive stop"


class TestSg2PhaseAtOp:
    """The R-phase leaves Ua at its last sweep point
    (r_center + delta); the Sg2 phase must restore Ua to the OP BEFORE
    sweeping Ug2 - otherwise Sg2 and mu_g1g2 carry a systematic Ua bias."""

    def test_ua_restored_before_first_ug2_set(self):
        run, _targets, sweeps = _sweeps(health_lamp(TOPOLOGY_PENTODE), 250.0, 200.0, stands_at=260.0)
        with _settles_noted() as noted:
            sweeps.of_the_screen()
        calls = [(name, target) for name, target, _stop in noted]
        assert calls, "sg2 phase made no set calls"
        assert calls[0] == ("Ua", 250.0), "Sg2 phase must restore Ua to OP before Ug2 sweep"
        assert [t for n, t in calls if n == "Ug2"] == [190.0, 210.0]
        # without this the NEXT calibrated set would settle from a stale
        # estimate of the voltage
        assert run.stands.ua == 250.0

    def test_stopped_sg2_phase_sends_nothing(self):
        """A cancelled worker must NOT set a voltage again after the
        emergency zero."""
        _run, _targets, sweeps = _sweeps(health_lamp(TOPOLOGY_PENTODE), 250.0, 200.0, stands_at=260.0,
                                         stop=lambda: True)
        with _settles_noted() as noted:
            sweeps.of_the_screen()
        assert noted == [], "stopped Sg2 phase must not command hardware"

    def test_run_srk_phase_passes_op_ua_not_r_center(self):
        """r_center and targets.target_ua are equal away from the limits of
        the device: target_ua=298 with delta=10 shifts r_center to 290, and
        here the two diverge."""
        run, targets, _unused = _sweeps(health_lamp(TOPOLOGY_PENTODE), 298.0, 200.0, stands_at=298.0)
        r_center, _ = compute_shifted_r_center(298.0, 10.0)
        assert r_center != 298.0, "precondition: r_center must differ from OP"
        with _settles_noted() as noted:
            _run_srk_phase(run, targets, {"ug1": -5.0, "ia": 10.0})
        calls = [(name, target) for name, target, _stop in noted]
        assert ("Ua", r_center + 10.0) in calls
        first_screen = next(at for at, (name, _target) in enumerate(calls) if name == "Ug2")
        assert calls[first_screen - 1] == ("Ua", 298.0), "Sg2 phase must receive the OP Ua, not r_center"


@pytest.mark.usefixtures("no_waiting")
class TestTheVoltagesComeUpUnderTheLock:
    """It does not shut every tube. Put on at once, 300 V of a plan stood on
    the screen of an ECL82 at one and a half of its power until the first step
    of the grid was read."""

    LOCK_V = 24.0

    class _Tube(FakeClient):
        """Draws nothing up to a voltage on its supply, and above it so many
        mA a volt, whatever the grid: a tube the lock does not shut."""

        def __init__(self, of: str, shut_up_to: float, ma_per_v: float) -> None:
            super().__init__()
            self.of, self.shut_up_to, self.ma_per_v = of, shut_up_to, ma_per_v
            self.told: List[tuple] = []

        def set_param(self, name: str, value: float) -> None:
            super().set_param(name, value)
            self.told.append((name, int(value)))

        def get_param(self, name: str, real: bool = False) -> int:
            if name in ("Ia", "Ig2"):
                ma = max(0.0, self.state[self.of] - self.shut_up_to) * self.ma_per_v
                return round(ma * 100)
            return super().get_param(name, real)

    def _set_up(self, tube: FakeClient, lamp: LampConfig, ua: float, ug2: float,
                stop: Any = None) -> None:
        _setup_op(a_run(tube, lamp, ug1=-self.LOCK_V, stop=stop), set_to(lamp, ua, -7.3, ug2))

    @pytest.mark.parametrize("start, target, k, triode, way", [
        # shut by the card up to 365 V, up to 326: one step
        (0.0, 250.0, 19.0, False, [250.0]), (0.0, 250.0, 17.0, True, [250.0]),
        # up to 153.6 V: one step there, then no more than 25 V at a time
        (0.0, 250.0, 8.0, False, [153.6, 177.7, 201.8, 225.9, 250.0]),
        (0.0, 110.0, 2.5, True, [48.0, 68.67, 89.33, 110.0]),
        # the card says nothing: the least factor there is
        (0.0, 150.0, 0.0, False, [115.2, 132.6, 150.0]), (0.0, 60.0, None, True, [38.4, 60.0]),
        # on its way already, there already, above it
        (200.0, 250.0, 8.0, False, [225.0, 250.0]), (250.0, 250.0, 8.0, False, [250.0]),
        (250.0, 100.0, 8.0, False, [100.0])])
    def test_in_steps_where_the_card_does_not_say_it_is_shut(
            self, start: float, target: float, k: Optional[float], triode: bool,
            way: List[float]) -> None:
        lamp = dataclasses.replace(
            health_lamp(TOPOLOGY_TRIODE if triode else TOPOLOGY_PENTODE), k=k)
        rises = _rises_under_the_lock(start, target, lamp, health_config(ug1_after_stop=-self.LOCK_V))
        assert rises == pytest.approx(way, abs=0.05)
        assert max((b - a for a, b in zip(rises, rises[1:])), default=0.0) <= 25.0

    @pytest.mark.parametrize("triode", [False, True], ids=["the screen", "the anode of a triode"])
    def test_over_a_limit_it_ends_there_with_both_off(self, triode: bool) -> None:
        """The grid has nothing left to close it with."""
        supply = "Ua" if triode else "Ug2"
        lamp = dataclasses.replace(
            health_lamp(TOPOLOGY_TRIODE if triode else TOPOLOGY_PENTODE),
            k=8.0 if not triode else 4.0, pa_max=3.0, pig2_max=None if triode else 1.0)
        tube = self._Tube(supply, shut_up_to=150.0 if not triode else 70.0, ma_per_v=0.2)
        with pytest.raises(HealthProtectionError) as ended:
            self._set_up(tube, lamp, ua=250.0, ug2=0.0 if triode else 300.0)
        payload = ended.value.payload
        assert (payload.step_idx, payload.total_steps) == (0, 17)
        highest = max(value for name, value in tube.told if name == supply)
        assert highest < (300 if not triode else 250)
        assert tube.told[-2:] == [("Ug2", 0), ("Ua", 0)]
        # (it was let no further over its limit than one step of the voltage)
        assert payload.measured_w < 2.0 * payload.limit_w

    def test_a_tube_that_is_shut_comes_to_its_point(self) -> None:
        tube = self._Tube("Ug2", shut_up_to=400.0, ma_per_v=1.0)
        lamp = dataclasses.replace(health_lamp(TOPOLOGY_PENTODE), k=8.0)
        self._set_up(tube, lamp, ua=250.0, ug2=250.0)
        assert [value for name, value in tube.told if name == "Ug2"] == [154, 178, 202, 226, 250]
        assert [value for name, value in tube.told if name == "Ua"] == [250]
        assert (tube.state["Ua"], tube.state["Ug2"]) == (250, 250)

    def test_nothing_goes_up_after_a_stop(self) -> None:
        tube = self._Tube("Ug2", shut_up_to=400.0, ma_per_v=1.0)
        lamp = dataclasses.replace(health_lamp(TOPOLOGY_PENTODE), k=8.0)
        with pytest.raises(RuntimeError, match="stopped"):
            self._set_up(tube, lamp, ua=250.0, ug2=250.0,
                         stop=lambda: tube.state["Ug2"] >= 178)
        assert max(value for name, value in tube.told if name == "Ug2") == 178


@pytest.mark.usefixtures("no_waiting")
class TestTheWayBackToThePointHearsAStop:
    """An emergency stop in the half second the anode and the screen were
    brought back after the sweeps: the waiting test sent its 250 V again, and
    they stood for two seconds."""

    class _Stopped(FakeClient):
        """Its user presses the stop right after the *nth* command."""

        def __init__(self, nth: int) -> None:
            super().__init__()
            self.state.update(Ua=275, Ug2=230, Ug1=encode_ug1(-7.3))
            self.nth, self.told = nth, []
            self.stopped = nth == 0

        def set_param(self, name: str, value: float) -> None:
            super().set_param(name, value)
            self.told.append((name, int(value)))
            if len(self.told) == self.nth:
                self.stopped = True
                self.state.update(Ua=0, Ug2=0)      # (the zeros of the window)

    @staticmethod
    def _bring_back(client: "TestTheWayBackToThePointHearsAStop._Stopped") -> None:
        lamp = health_lamp(TOPOLOGY_PENTODE)
        _restore_op(a_run(client, lamp, ua=275.0, ug1=-7.3, ug2=230.0, stop=lambda: client.stopped),
                    set_to(lamp, 250.0, -7.3, 250.0))

    @pytest.mark.parametrize("nth", [0, 1, 2])
    def test_and_sends_nothing_after_it(self, nth: int) -> None:
        client = self._Stopped(nth)
        self._bring_back(client)
        assert client.told == [("Ua", 250), ("Ug2", 250)][:nth]
        assert (client.state["Ua"], client.state["Ug2"]) == ((0, 0) if nth else (275, 230))

    def test_without_one_both_are_back(self) -> None:
        client = self._Stopped(9)
        self._bring_back(client)
        assert (client.state["Ua"], client.state["Ug2"]) == (250, 250)

    def test_the_sleep_between_two_looks_is_cut_short_by_it(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The window that closed in it left a thread of the test alive."""
        slept: List[float] = []
        monkeypatch.setattr("time.sleep", slept.append)
        with pytest.raises(RuntimeError, match="stopped"):
            _run_stabilized_ia80(a_run(FakeClient(), cfg=health_config(health_emission_sample_period_s=2.0),
                                       stop=lambda: len(slept) >= 3), warmup_s=120)
        assert len(slept) == 3 and max(slept) <= 0.1


@pytest.mark.parametrize("warmup_s, longest", [(0, 45), (30, 45), (100, 50), (240, 120), (900, 120)])
def test_a_step_is_given_half_the_warm_up_within_bounds(warmup_s: int, longest: int) -> None:
    """A slow cathode has the time it takes, and a mistyped card not all day. A
    quick one has the least time, 35 s, and the five readings two seconds apart
    that tell whether it has settled by then."""
    assert _settles_within_s(AppConfig(), warmup_s) == longest


@pytest.mark.usefixtures("no_waiting")
class TestUh80EventCalibrated:
    """The wait at the reduced heater is watched by its events: every reading
    in them goes through the calibration, or the window shows another heater
    and another power than the tube has."""

    def test_uh80_event_readings_calibrated(self):
        client = FakeClient()
        # Prime an OP so the fake Ia/Ig2 model yields non-zero currents.
        client.state["Ua"] = 200
        client.state["Ug1"] = encode_ug1(-7.3)
        cal = _make_cal(channel="ig2", read_gain=1.05)
        cal.set_channel("uh", "read", 1.02, 0.0)
        cal.set_channel("ih", "read", 0.98, 0.0)
        cal.set_channel("ua", "read", 1.03, 0.0)

        events = []
        # the clock is left real: the loop exits via the stability check
        # (slope threshold 1000 → stable at the 3rd sample), and even a
        # degenerate timeout exit still emits >= 1 event to assert on.
        _run_stabilized_ia80(a_run(client, calibration=cal, progress=events.append), warmup_s=120)

        uh80 = [e for e in events if e.get("event") == HEALTH_EVENT_UH80_STABILIZING]
        assert len(uh80) >= 1
        ev = uh80[-1]
        # Expected = apply_read of the decoded device reading; the fake
        # client state is constant, so re-reading it here is exact.
        expected_ig2 = cal.apply_read(
            "ig2", decode_ig2(client.get_param("Ig2", real=True)))
        expected_uh = cal.apply_read(
            "uh", decode_uh(client.get_param("Uh", real=True)))
        expected_ih = cal.apply_read(
            "ih", decode_ih(client.get_param("Ih", real=True)))
        assert ev["ig2_ma"] == pytest.approx(expected_ig2, abs=5e-7)
        assert ev["uh"] == pytest.approx(expected_uh, abs=5e-7)
        assert ev["ih"] == pytest.approx(expected_ih, abs=5e-7)
        # the window shows Pa = Ua * Ia from the event: its own anode voltage
        expected_ua = cal.apply_read(
            "ua", float(client.get_param("Ua", real=True)))
        assert ev["ua"] == pytest.approx(expected_ua, abs=5e-7)

    def test_uh80_event_ia_calibrated_by_the_range_flag(self):
        """ia_ma must come from the snapshot + the slot its flag names: a
        16 mA reading reported on the 200 mA range takes the ia_high fit.
        The single Ia read answers with other numbers, so a loop still on
        it cannot pass."""
        client = FakeClient()
        client.state["Ua"] = 200
        client.state["Ug1"] = encode_ug1(-7.3)
        frame = dataclasses.replace(snapshot_from_params(client), ia=1600, ia_range=1)   # 16.00 mA, 200 mA range
        client.get_snapshot = lambda: frame
        client.get_ia_real = lambda: (999, 0)
        cal = CalibrationData()
        cal.set_channel("ia_low", "read", 2.0, 0.0)
        cal.set_channel("ia_high", "read", 3.0, 0.0)
        events = []
        _run_stabilized_ia80(a_run(client, calibration=cal, progress=events.append), warmup_s=120)
        uh80 = [e for e in events if e.get("event") == HEALTH_EVENT_UH80_STABILIZING]
        assert len(uh80) >= 1
        assert uh80[-1]["ia_ma"] == pytest.approx(48.0, abs=5e-7)

    def test_uh80_stabilisation_stops_on_a_hardware_error_in_the_frame(self):
        """The error mask of the snapshot ends the stabilisation at once: a
        protection trip must not be averaged into a settled Ia."""
        client = FakeClient()
        client.state["Ua"] = 200
        client.state["Ug1"] = encode_ug1(-7.3)
        client.state["Er"] = ERR_OVERIA
        with pytest.raises(RuntimeError, match="Hardware protection"):
            _run_stabilized_ia80(a_run(client, progress=lambda e: None), warmup_s=120)


class _RecordingFakeClient(FakeClient):
    """FakeClient that also records every set_param (name, value)."""

    def __init__(self):
        super().__init__()
        self.set_calls = []

    def set_param(self, name, value):
        self.set_calls.append((name, int(value)))
        super().set_param(name, value)


@pytest.mark.usefixtures("no_waiting")
class TestEmissionHeaterMode:
    """Emission drives the heater on the lamp's actual channel — a
    current-heater lamp (uh=0, ih>0) must NOT be sent Uh=0 (heater off)."""

    def test_emission_current_heater_drives_ih_not_uh_zero(self):
        client = _RecordingFakeClient()
        lamp = dataclasses.replace(health_lamp(TOPOLOGY_TRIODE), uh=0.0, ih=0.3)
        _run_emission(a_run(client, lamp, ua=250.0, ug1=-5.0), set_to(lamp, 250.0, -5.0), warmup_s=0)
        names = [n for n, _ in client.set_calls]
        assert "Ih" in names, "current-heater emission must drive Ih"
        assert ("Uh", 0) not in client.set_calls, "current-heater emission must never send Uh=0"


@pytest.mark.usefixtures("no_waiting")
class TestStopAbortsSrk:
    """A stop during the SRK phases must ABORT (raise), not produce a
    partial result that could be saved as a personal baseline."""

    def test_run_health_test_raises_when_stopped_after_srk(self):
        op_point = {"ua": 250.0, "ug1": -5.0, "ug2": 0.0, "ia": 10.0,
                    "ig2": 0.0, "uh": 6.3, "ih": 0.76, "er": 0}
        lamp = health_lamp(TOPOLOGY_TRIODE)
        srk = Slopes(s=1.0, r=1.0, k=1.0, s_both=None, r_both=None, sg2=None, mu_g1g2=None, uncertainty={},
                     sg2_rel=None, steps=srk_steps(set_to(lamp, 250.0, -5.0), health_config()))
        with patch.object(H, "_setup_op", return_value=op_point), \
             patch.object(H, "_run_srk_phase", return_value=srk):
            with pytest.raises(RuntimeError):
                run_health_test(
                    client=FakeClient(), lamp=lamp, cfg=health_config(),
                    calibration=CalibrationData(), lamp_id="L", name="n",
                    reference_mode=REFERENCE_SOURCE_DATASHEET, reference=None,
                    emission_enabled=False, warmup_s=0,
                    measurement_plan={"srk": {"delta_ua": 25, "delta_ug1": 0.84,
                                              "points": 5, "repeats": 3}},
                    stop=lambda: True)
