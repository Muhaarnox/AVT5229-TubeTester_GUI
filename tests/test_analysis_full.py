"""Tests for analysis, quality scoring, matching, aging and topology.

Covers:
  - analysis: S/R/K computation, zone filtering (triode/pentode)
  - quality: tube scoring, matching, aging trend
  - topology: is_triode across config, analysis, quality
"""

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pytest

from lm19.analysis import (
    Zone, compute_k, compute_sr_zone, count_in_zone,
)
from lm19.quality import (
    compute_quality, compute_matching, compute_matching_curves,
    compute_aging_trend,
)
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
    VERDICT_GOOD,
)


# ======================================================================
# Helpers
# ======================================================================

class _FakeLampConfig:
    """Minimal LampConfig stand-in for testing."""
    def __init__(self, ua=250.0, ug1=-8.5, ug2=170.0, ia=48.0,
                 s=11.0, r=None, k=None):
        self.ua = ua
        self.ug1 = ug1
        self.ug2 = ug2
        self.ia = ia
        self.s = s
        self.r = r or 0
        self.k = k or 0


# ======================================================================
# Analysis tests
# ======================================================================

class TestAnalysis:
    """Test S/R/K computation."""

    def test_compute_k(self):
        """K = S * R (amplification factor)."""
        s = 10.0
        r = 20.0
        k = compute_k(s, r)
        assert k == 200.0

    def test_compute_k_none(self):
        """K should be None if S or R is None."""
        assert compute_k(None, 20.0) is None
        assert compute_k(10.0, None) is None

    def test_zone_filtering(self):
        """Only points inside the zone should be counted."""
        points = [
            {"ua": 200, "ug1": -2.0, "ug2": 170.0, "ia": 5.0},
            {"ua": 200, "ug1": -2.0, "ug2": 170.0, "ia": 6.0},
            {"ua": 500, "ug1": -2.0, "ug2": 170.0, "ia": 20.0},  # outside
        ]
        zone = Zone(ua_min=100, ua_max=300, ug1_min=-3, ug1_max=-1,
                    ug2=170.0)
        assert count_in_zone(points, zone) == 2

    def test_zone_triode_mode(self):
        """In triode mode (ug2_track_ua), ug2 should match ua+offset."""
        points = [
            {"ua": 200, "ug1": -2.0, "ug2": 200.0, "ia": 5.0},  # ug2=ua
            {"ua": 200, "ug1": -2.0, "ug2": 170.0, "ia": 5.0},  # wrong ug2
        ]
        zone = Zone(ua_min=100, ua_max=300, ug1_min=-3, ug1_max=-1,
                    ug2_track_ua=True, ug2_offset=0.0)
        assert count_in_zone(points, zone) == 1

# How a zone is told which tube it looks at, and where the screen of a
# reading stood then.
_MODES = {
    TOPOLOGY_TRIODE: (dict(is_triode=True), lambda ua: 0.0),
    TOPOLOGY_PENTODE: (dict(ug2=250.0), lambda ua: 250.0),
    TOPOLOGY_TRIODE_CONNECTED: (dict(ug2_track_ua=True, ug2_offset=5.0),
                                lambda ua: ua + 5.0),
}


def _plane(mode: str, levels: Dict[float, Iterable[float]], s: float = 10.0,
           r: float = 20.0) -> List[Dict]:
    """Readings of a tube whose S (mA/V) and R (kOhm) are the same
    everywhere, at the anode voltages given for each grid level."""
    screen = _MODES[mode][1]
    return [{"ua": float(ua), "ug1": ug1, "ug2": screen(ua),
             "ia": s * ug1 + ua / r + 120.0}
            for ug1, uas in levels.items() for ua in uas]


def _zone(mode: str, ua: Tuple[float, float], ug1: Tuple[float, float]) -> Zone:
    return Zone(ua_min=ua[0], ua_max=ua[1], ug1_min=ug1[0], ug1_max=ug1[1],
                **_MODES[mode][0])


def _read(points: List[Dict], zone: Zone) -> Tuple[Optional[float], Optional[float]]:
    """The zone of a measurement that read its grid exactly as asked."""
    return compute_sr_zone(points, zone, [p["ug1"] for p in points])


_ANODE_V = (200, 220, 240)
_EVERY_MODE = pytest.mark.parametrize("mode", sorted(_MODES))


class TestComputeSrZone:
    """S and R of a zone, on readings that lie on a plane: both are known
    exactly."""

    @_EVERY_MODE
    def test_a_full_grid(self, mode: str) -> None:
        points = _plane(mode, {-8.0: _ANODE_V, -7.0: _ANODE_V, -6.0: _ANODE_V})
        assert _read(points, _zone(mode, (190, 250), (-8.5, -5.5))) == (
            pytest.approx(10.0), pytest.approx(20.0))

    @pytest.mark.parametrize("mode", [TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED])
    def test_an_anode_that_moves_with_the_grid_level(self, mode: str) -> None:
        """A supply that gives way under the current: the line along the
        grid alone would read 9 mA/V here, the line along the anode alone
        a negative resistance."""
        points = _plane(mode, {-8.0: (230, 250), -7.0: (210, 230), -6.0: (190, 210)})
        assert _read(points, _zone(mode, (180, 260), (-8.5, -5.5))) == (
            pytest.approx(10.0), pytest.approx(20.0))

    @_EVERY_MODE
    def test_one_anode_voltage_gives_s_alone(self, mode: str) -> None:
        points = _plane(mode, {-8.0: [220], -7.0: [220], -6.0: [220]})
        assert _read(points, _zone(mode, (190, 250), (-8.5, -5.5))) == (
            pytest.approx(10.0), None)

    @_EVERY_MODE
    def test_one_grid_level_gives_r_alone(self, mode: str) -> None:
        points = _plane(mode, {-7.0: _ANODE_V})
        assert _read(points, _zone(mode, (190, 250), (-7.3, -6.7))) == (
            None, pytest.approx(20.0))

    @_EVERY_MODE
    def test_one_level_whose_readings_wander_gives_no_s(self, mode: str) -> None:
        """A few hundredths of a volt are the noise of the reading: the line
        through them has any slope."""
        points = [dict(p, ug1=p["ug1"] + off) for p, off in zip(
            _plane(mode, {-7.0: _ANODE_V}), (-0.03, 0.04, 0.0))]
        s, r = compute_sr_zone(
            points, _zone(mode, (190, 250), (-7.3, -6.7)), [-7.0] * len(points))
        assert s is None and r == pytest.approx(20.0, rel=0.05)

    @_EVERY_MODE
    @pytest.mark.parametrize("readings", [0, 1])
    def test_too_few_readings_give_neither(self, readings: int, mode: str) -> None:
        points = _plane(mode, {-7.0: [220]})[:readings]
        assert _read(points, _zone(mode, (190, 250), (-8.5, -5.5))) == (None, None)

    @pytest.mark.parametrize("mode, s_within, r_within", [
        (TOPOLOGY_TRIODE, 0.05, 0.05), (TOPOLOGY_PENTODE, 0.05, 0.15)])
    def test_the_noise_of_the_readings(self, mode: str, s_within: float,
                                       r_within: float) -> None:
        """A hundredth of a milliamp times five, the step of the meter,
        strewn over a hundred readings."""
        noise = np.random.default_rng(42)
        levels = {ug1: range(200, 250, 2) for ug1 in (-8.0, -7.0, -6.0, -5.0)}
        points = [dict(p, ia=p["ia"] + noise.normal(0.0, 0.05))
                  for p in _plane(mode, levels)]
        s, r = _read(points, _zone(mode, (190, 250), (-8.5, -4.5)))
        assert s == pytest.approx(10.0, rel=s_within)
        assert r == pytest.approx(20.0, rel=r_within)

    @_EVERY_MODE
    def test_readings_outside_of_the_zone_have_no_say_in_s(self, mode: str) -> None:
        """A level far below the zone, where the tube is another one."""
        points = _plane(mode, {-8.0: _ANODE_V, -7.0: _ANODE_V, -6.0: _ANODE_V})
        stray = [dict(p, ug1=-20.0, ia=0.01) for p in points[:3]]
        s, _ = _read(points + stray, _zone(mode, (190, 250), (-8.5, -5.5)))
        assert s == pytest.approx(10.0)


# ======================================================================
# Quality tests
# ======================================================================

class TestQuality:
    """Test tube quality scoring."""

    def test_quality_no_config(self):
        """No lamp config should return N/A."""
        q = compute_quality([], None)
        assert q.verdict == "N/A"


class TestMatching:
    """Test tube matching analysis."""

    def test_identical_tubes(self):
        """Identical tubes should match 100%."""
        points = [
            {"ua": 100, "ug1": -1.0, "ia": 5.0},
            {"ua": 200, "ug1": -1.0, "ia": 12.0},
            {"ua": 100, "ug1": -2.0, "ia": 3.0},
            {"ua": 200, "ug1": -2.0, "ia": 8.0},
        ]
        result = compute_matching(points, points)
        assert result is not None
        assert result.mean_delta == pytest.approx(0.0, abs=5e-6)
        assert result.match_pct == pytest.approx(100.0, abs=0.05)

    def test_different_tubes(self):
        """The mean and the largest difference are of the readings as they
        are; the match weighs them by the root of the mean current, 2 at 4 mA
        and 3 at 9 mA, and is told against the current weighed the same."""
        points_a = [
            {"ua": 100, "ug1": -1.0, "ia": 3.5},
            {"ua": 200, "ug1": -1.0, "ia": 8.0},
        ]
        points_b = [
            {"ua": 100, "ug1": -1.0, "ia": 4.5},
            {"ua": 200, "ug1": -1.0, "ia": 10.0},
        ]
        result = compute_matching(points_a, points_b)
        assert result is not None
        assert result.mean_delta == pytest.approx(1.5)
        assert result.max_delta == pytest.approx(2.0)
        rms = ((2 * 1.0 ** 2 + 3 * 2.0 ** 2) / 5) ** 0.5
        assert result.rms_delta == pytest.approx(rms)
        assert result.match_pct == pytest.approx(100.0 * (1.0 - rms / 7.0))

    def test_no_common_ug1(self):
        """No common Ug1 should return None."""
        a = [{"ua": 100, "ug1": -1.0, "ia": 5.0}]
        b = [{"ua": 100, "ug1": -5.0, "ia": 3.0}]
        assert compute_matching(a, b) is None

    def test_matching_curves(self):
        """The difference is A less B over the anode voltages the two have in
        common, in mA and in per cent of their mean."""
        points_a = [
            {"ua": 100, "ug1": -1.0, "ia": 5.0},
            {"ua": 200, "ug1": -1.0, "ia": 12.0},
        ]
        points_b = [
            {"ua": 100, "ug1": -1.0, "ia": 6.0},
            {"ua": 200, "ug1": -1.0, "ia": 13.0},
        ]
        curves = compute_matching_curves(points_a, points_b)
        assert len(curves) == 1
        assert curves[0]["ug1"] == -1.0
        ua_values = curves[0]["ua_values"]
        assert (ua_values[0], ua_values[-1]) == (100.0, 200.0)
        assert curves[0]["delta_ia"] == [pytest.approx(-1.0)] * len(ua_values)
        assert curves[0]["delta_pct"][0] == pytest.approx(-100.0 / 5.5)
        assert curves[0]["delta_pct"][-1] == pytest.approx(-100.0 / 12.5)


class TestAgingTrend:
    """Test aging trend extraction."""

    def test_sorted_by_timestamp(self):
        """Results should be sorted by timestamp."""
        measurements = [
            {"timestamp": "2026-02-03", "srk": {"s": 10, "r": 20, "k": 200},
             "points": [], "name": "C"},
            {"timestamp": "2026-02-01", "srk": {"s": 11, "r": 22, "k": 242},
             "points": [], "name": "A"},
            {"timestamp": "2026-02-02", "srk": {"s": 10.5, "r": 21, "k": 220},
             "points": [], "name": "B"},
        ]
        trend = compute_aging_trend(measurements)
        assert len(trend) == 3
        assert trend[0].timestamp == "2026-02-01"
        assert trend[1].timestamp == "2026-02-02"
        assert trend[2].timestamp == "2026-02-03"

    def test_srk_extraction(self):
        """S/R/K should be extracted from measurement data."""
        measurements = [
            {"timestamp": "2026-01-01", "srk": {"s": 11.2, "r": 15.0, "k": 168.0},
             "points": [], "name": "Test"},
        ]
        trend = compute_aging_trend(measurements)
        assert len(trend) == 1
        assert trend[0].s == pytest.approx(11.2)
        assert trend[0].r == pytest.approx(15.0)

    def test_ia_at_operating_point(self):
        """Should find Ia nearest to nominal operating point."""
        lamp = _FakeLampConfig(ua=250, ug1=-8.5, ug2=170, ia=48)
        measurements = [
            {"timestamp": "2026-01-01", "srk": {},
             "points": [
                 {"ua": 250, "ug1": -8.5, "ug2": 170, "ia": 45.0},
                 {"ua": 100, "ug1": -2.0, "ug2": 170, "ia": 10.0},
             ], "name": "Test"},
        ]
        trend = compute_aging_trend(measurements, lamp)
        assert trend[0].ia_at_op == pytest.approx(45.0)

    def test_empty_measurements(self):
        """Empty list should return empty trend."""
        assert compute_aging_trend([]) == []


# ======================================================================
# Topology / is_triode tests
# ======================================================================

class TestTopology:
    """Test topology field and is_triode across modules."""

    # -- config.py --

    def test_load_lamps_has_topology(self):
        """Every lamp in lamps.json should have a topology field."""
        from lm19.config import load_lamps
        lamps = load_lamps()
        for lamp in lamps:
            assert lamp.topology in (TOPOLOGY_TRIODE, TOPOLOGY_PENTODE), (
                f"{lamp.tube_type}: topology={lamp.topology!r}")

    def test_triode_is_triode(self):
        """ECC83 (12AX7) should be a triode."""
        from lm19.config import load_lamps, find_lamp
        lamps = load_lamps()
        lamp = find_lamp(lamps, "ECC83")
        assert lamp is not None
        assert lamp.topology == TOPOLOGY_TRIODE
        assert lamp.is_triode

    def test_pentode_is_not_triode(self):
        """EL84 should be a pentode."""
        from lm19.config import load_lamps, find_lamp
        lamps = load_lamps()
        lamp = find_lamp(lamps, "EL84")
        assert lamp is not None
        assert lamp.topology == TOPOLOGY_PENTODE
        assert not lamp.is_triode

    def test_topology_default_pentode(self, tmp_path):
        """A card of lamps.json that names no topology is a pentode: a
        triode card with its topology taken away loads as one."""
        import json
        from unittest.mock import patch
        from lm19 import config
        shipped = json.loads((Path(config.__file__).resolve().parents[1]
                              / "config" / "lamps.json").read_text(encoding="utf-8"))
        card = dict(next(item for item in shipped["lamps"]
                         if item.get("topology") == TOPOLOGY_TRIODE))
        del card["topology"]
        (Path(tmp_path) / "config").mkdir()
        (Path(tmp_path) / "config" / "lamps.json").write_text(
            json.dumps({"lamps": [card]}), encoding="utf-8")
        with patch.object(config, "_resolve_paths", return_value=Path(tmp_path)):
            lamps = config.load_lamps()
        assert len(lamps) == 1
        assert lamps[0].topology == TOPOLOGY_PENTODE
        assert not lamps[0].is_triode

    # -- analysis.py --

    def test_in_zone_triode_skips_ug2(self):
        """Zone with is_triode=True should accept any ug2 value."""
        points = [
            {"ua": 200, "ug1": -2.0, "ug2": 999.0, "ia": 5.0},
            {"ua": 200, "ug1": -2.0, "ug2": 0.0, "ia": 6.0},
        ]
        zone = Zone(ua_min=100, ua_max=300, ug1_min=-3, ug1_max=-1,
                    ug2=200.0, is_triode=True)
        # Both points should be in zone (ug2 check skipped)
        assert count_in_zone(points, zone) == 2

    def test_in_zone_pentode_checks_ug2(self):
        """Zone without is_triode should filter by ug2."""
        points = [
            {"ua": 200, "ug1": -2.0, "ug2": 200.0, "ia": 5.0},  # match
            {"ua": 200, "ug1": -2.0, "ug2": 999.0, "ia": 6.0},  # no match
        ]
        zone = Zone(ua_min=100, ua_max=300, ug1_min=-3, ug1_max=-1,
                    ug2=200.0, is_triode=False)
        assert count_in_zone(points, zone) == 1

    # -- quality.py --

    def test_quality_triode(self):
        """Quality scoring for triode should work without Ug2."""
        from lm19.config import LampConfig
        lamp = LampConfig(
            tube_type="TEST_TRIODE", socket="G", anodes=1, warmup_s=120, topology=TOPOLOGY_TRIODE,
            uh=12.6, ih=0, ug1=-8.5, ua=250, ia=10.5, ug2=0, ig2=0,
            s=2.2, r=7.7, k=17, ranges={}, limits={},
        )
        points = [{"ua": 250, "ug1": -8.5, "ug2": 0, "ia": 10.5}]
        srk = {"s": 2.2, "r": 7.7, "k": 17.0}
        q = compute_quality(points, lamp, srk)
        assert q.verdict == VERDICT_GOOD  # 100% Ia, 100% S → avg 100%
        assert q.ia_pct == pytest.approx(100.0, abs=0.5)
        assert q.s_pct == pytest.approx(100.0, abs=0.5)


class TestUnifiedRSignPolicy:
    """Physical Rp is positive — a negative dIa/dUa slope (noise)
    must yield None with a WARNING on every R path; one path used to
    return a negative R silently."""

    def test_compute_srk_direct_negative_slope_none(self, caplog):
        import logging
        from lm19.analysis import compute_srk_direct
        with caplog.at_level(logging.WARNING, logger="lm19.analysis"):
            s, r, k = compute_srk_direct(
                s_ug1=[-3.0, -2.0], s_ia=[5.0, 8.0],
                r_ua=[100.0, 200.0], r_ia=[10.0, 4.0])   # Ia falls with Ua
        assert r is None
        assert k is None
        assert any("negative" in rec.getMessage() for rec in caplog.records), \
            "a negative R dropped without a word"

    def test_positive_slope_unchanged(self):
        import pytest
        from lm19.analysis import compute_srk_direct
        s, r, k = compute_srk_direct(
            s_ug1=[-3.0, -2.0], s_ia=[5.0, 8.0],
            r_ua=[100.0, 200.0], r_ia=[4.0, 10.0])
        assert r == pytest.approx((200.0 - 100.0) / (10.0 - 4.0))
