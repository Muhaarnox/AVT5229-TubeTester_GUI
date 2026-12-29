"""The Health tab without its window, its Match panel, and the functions of
``app.health_history`` both go by: the filter of the history, the pool of a
match, the rows and the words of its result."""

from dataclasses import replace
import re
from typing import List
from unittest.mock import MagicMock

import pytest
from PySide6.QtTest import QTest

from app.health_columns import StepsColumn
from app.health_history import (
    entry_matches_filter,
    build_matching_conditions,
    build_match_active,
    build_match_entry_info,
)
from lm19.app_config import AppConfig
from lm19.tube_matching import (
    MATCH_MODE_GROUPS,
    MATCH_MODE_SIMILAR,
    MatchGroup,
    MatchResult,
    TubeRecord,
    PAIR_ALGORITHM_GREEDY,
    PAIR_ALGORITHM_OPTIMAL,
)
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    VERDICT_GOOD,
    VERDICT_REPLACE,
    VERDICT_STRONG,
    VERDICT_WEAK,
)
from i18n_setup import t
from lm19 import health_events
from lm19.health_events import (
    HEALTH_EVENT_BIAS_SERVO_ACCEPT,
    HEALTH_EVENT_LIVE_POINT,
    HEALTH_EVENT_OP_RAMP,
    HEALTH_EVENT_SRK_PROGRESS,
    HEALTH_EVENT_STEP,
    HEALTH_EVENT_UH80_STABILIZING,
    HEALTH_PHASE_OP,
    HEALTH_PHASE_SRK,
    HEALTH_PHASE_UH80,
    STEP_EMISSION_100,
    STEP_EMISSION_80,
    STEP_OP,
    STEP_R,
    STEP_S,
    STEP_SG2,
)
from lm19.health import STEP_BIAS_SERVO_OP, STEP_BIAS_SERVO_RESTORE
from lm19.io_utils import lamp_key
from PySide6.QtGui import QColor
from app.ui_theme import (
    HEALTH_PROGRESS_OP, HEALTH_PROGRESS_SRK, HEALTH_PROGRESS_UH80, HEALTH_STEP_EMISSION_100,
    HEALTH_STEP_EMISSION_80, HEALTH_STEP_OP, HEALTH_STEP_SRK,
)
from lm19.calibration import SET_LIMITS
from lm19.config import load_lamps
from tests._health_rig import FakeClient, health_config, health_lamp, make_health_tab, tab_of_the_card
from tests._sim_rig import wait_for

pytestmark = pytest.mark.usefixtures("qapp", "no_waiting")


# ===========================================================================
# Tests
# ===========================================================================


class TestEntryMatchesFilter:
    """Test the pure filter predicate."""

    def _entry(self, lamp_id="L1", name="scan", ug2_mode=TOPOLOGY_PENTODE,
               index=75.0, timestamp="2024-01-01"):
        return {
            "lamp_id": lamp_id,
            "name": name,
            "timestamp": timestamp,
            "conditions": {"ug2_mode": ug2_mode},
            "health": {"index": index},
        }

    def test_no_filters_all_visible(self):
        assert entry_matches_filter(self._entry()) is True

    def test_regex_matches_lamp_id(self):
        assert entry_matches_filter(
            self._entry(lamp_id="EL34-A"),
            regex=re.compile("EL34", re.IGNORECASE),
        ) is True

    def test_regex_matches_name(self):
        assert entry_matches_filter(
            self._entry(name="morning test"),
            regex=re.compile("morning", re.IGNORECASE),
        ) is True

    def test_regex_no_match(self):
        assert entry_matches_filter(
            self._entry(lamp_id="L1", name="scan"),
            regex=re.compile("xyz"),
        ) is False

    def test_mode_filter_match(self):
        assert entry_matches_filter(
            self._entry(ug2_mode=TOPOLOGY_PENTODE),
            mode_filter=TOPOLOGY_PENTODE,
        ) is True

    def test_mode_filter_no_match(self):
        assert entry_matches_filter(
            self._entry(ug2_mode=TOPOLOGY_TRIODE),
            mode_filter=TOPOLOGY_PENTODE,
        ) is False

    def test_mode_filter_all_passes(self):
        assert entry_matches_filter(
            self._entry(ug2_mode=TOPOLOGY_TRIODE),
            mode_filter="all",
        ) is True

    @pytest.mark.parametrize("index, verdict", [
        (90, VERDICT_STRONG), (70, VERDICT_GOOD), (50, VERDICT_WEAK),
        (20, VERDICT_REPLACE), (None, None)])
    def test_a_record_passes_under_its_own_verdict_alone(self, index, verdict):
        """The verdict is read from the index; a record without one passes
        under none."""
        passes = [asked for asked in (VERDICT_STRONG, VERDICT_GOOD, VERDICT_WEAK,
                                      VERDICT_REPLACE)
                  if entry_matches_filter(
                      self._entry(index=index), verdict_filter=asked,
                      cfg=AppConfig(health_verdict_strong_min=85, health_verdict_good_min=65, health_verdict_weak_min=40))]
        assert passes == ([verdict] if verdict else [])

    def test_combined_regex_and_mode(self):
        assert entry_matches_filter(
            self._entry(lamp_id="EL34", ug2_mode=TOPOLOGY_PENTODE),
            regex=re.compile("EL34"),
            mode_filter=TOPOLOGY_PENTODE,
        ) is True

    def test_combined_regex_matches_but_mode_fails(self):
        assert entry_matches_filter(
            self._entry(lamp_id="EL34", ug2_mode=TOPOLOGY_TRIODE),
            regex=re.compile("EL34"),
            mode_filter=TOPOLOGY_PENTODE,
        ) is False


class TestBuildMatchingConditions:
    def _entry(self, ua=250.0, ug1=-8.0, ug2=250.0, ug2_mode=TOPOLOGY_PENTODE):
        return {
            "conditions": {
                "ua": ua, "ug1": ug1, "ug2": ug2,
                "ug2_mode": ug2_mode,
            }
        }

    def test_basic(self):
        entries = [self._entry(ua=250, ug1=-8, ug2=250)]
        result = build_matching_conditions(entries, TOPOLOGY_PENTODE)
        assert result == (250.0, -8.0, 250.0, TOPOLOGY_PENTODE, False)

    def test_no_matching_mode(self):
        entries = [self._entry(ug2_mode=TOPOLOGY_TRIODE)]
        result = build_matching_conditions(entries, TOPOLOGY_PENTODE)
        assert result is None

    def test_the_conditions_most_lamps_share_are_taken(self):
        """Not those of the entry that stands first."""
        lone = self._entry(ua=200, ug1=-5, ug2=200)
        lone["lamp_id"] = "A"
        shared = []
        for lamp in ("B", "C"):
            entry = self._entry(ua=300, ug1=-10, ug2=300)
            entry["lamp_id"] = lamp
            shared.append(entry)
        result = build_matching_conditions([lone] + shared, TOPOLOGY_PENTODE)
        assert result == (300.0, -10.0, 300.0, TOPOLOGY_PENTODE, False)

    def test_rounds_values(self):
        entries = [self._entry(ua=250.123, ug1=-8.456, ug2=249.789)]
        result = build_matching_conditions(entries, TOPOLOGY_PENTODE)
        assert result == (250.1, -8.5, 249.8, TOPOLOGY_PENTODE, False)

    def test_the_servo_flag_is_part_of_the_conditions(self):
        """A test run under the bias servo is not matched with one at a
        fixed bias: the flag stands in the key the pools are built by."""
        entry = self._entry()
        entry["conditions"]["bias_servo"] = True
        assert build_matching_conditions([entry], TOPOLOGY_PENTODE) == (
            250.0, -8.0, 250.0, TOPOLOGY_PENTODE, True)


class TestBuildMatchEntryInfo:
    def test_empty_result(self):
        result = MatchResult(mode=MATCH_MODE_GROUPS, groups=[], unmatched=[])
        assert build_match_entry_info(result) == {}

    def test_groups_have_number_and_delta(self):
        rec1 = TubeRecord(lamp_id="L1", timestamp="t1", an=1, ia=50, s=8, r=20)
        rec2 = TubeRecord(lamp_id="L2", timestamp="t2", an=1, ia=55, s=8.5, r=21)
        g = MatchGroup(number=1, records=[rec1, rec2], delta=3.5)
        result = MatchResult(mode=MATCH_MODE_GROUPS, groups=[g], unmatched=[])
        info = build_match_entry_info(result)
        assert info[("L1", "t1")] == (1, 3.5)
        assert info[("L2", "t2")] == (1, 3.5)

    def test_unmatched_has_zero_group(self):
        rec = TubeRecord(lamp_id="L3", timestamp="t3", an=1, ia=30, s=5, r=15)
        result = MatchResult(mode=MATCH_MODE_GROUPS, groups=[], unmatched=[rec])
        info = build_match_entry_info(result)
        assert info[("L3", "t3")] == (0, 0.0)

    def test_groups_and_unmatched_in_one_result(self):
        """A tube left without a group stands beside the grouped ones
        in the same result."""
        rec1 = TubeRecord(lamp_id="L1", timestamp="t1", an=1, ia=50, s=8, r=20)
        rec2 = TubeRecord(lamp_id="L2", timestamp="t2", an=1, ia=55, s=8.5, r=21)
        left = TubeRecord(lamp_id="L3", timestamp="t3", an=1, ia=30, s=5, r=15)
        g = MatchGroup(number=1, records=[rec1, rec2], delta=3.0)
        result = MatchResult(mode=MATCH_MODE_GROUPS, groups=[g], unmatched=[left])
        assert build_match_entry_info(result) == {
            ("L1", "t1"): (1, 3.0), ("L2", "t2"): (1, 3.0),
            ("L3", "t3"): (0, 0.0)}

    def test_multiple_groups(self):
        r1 = TubeRecord(lamp_id="L1", timestamp="t1", an=1, ia=50, s=8, r=20)
        r2 = TubeRecord(lamp_id="L2", timestamp="t2", an=1, ia=55, s=8.5, r=21)
        r3 = TubeRecord(lamp_id="L3", timestamp="t3", an=1, ia=60, s=9, r=22)
        g1 = MatchGroup(number=1, records=[r1, r2], delta=2.0)
        g2 = MatchGroup(number=2, records=[r3], delta=0.0)
        result = MatchResult(mode=MATCH_MODE_GROUPS, groups=[g1, g2], unmatched=[])
        info = build_match_entry_info(result)
        assert info[("L1", "t1")][0] == 1
        assert info[("L3", "t3")][0] == 2


class TestBuildMatchActive:
    def test_empty_result(self):
        result = MatchResult(mode=MATCH_MODE_GROUPS, groups=[], unmatched=[])
        assert build_match_active(result) == set()

    def test_with_groups_and_unmatched(self):
        rec1 = TubeRecord(lamp_id="L1", timestamp="t1", an=1,
                          ia=50, s=8.0, r=20.0)
        rec2 = TubeRecord(lamp_id="L2", timestamp="t2", an=1,
                          ia=55, s=8.5, r=21.0)
        rec3 = TubeRecord(lamp_id="L3", timestamp="t3", an=1,
                          ia=30, s=5.0, r=15.0)
        group = MatchGroup(number=1, records=[rec1, rec2], delta=5.0)
        result = MatchResult(mode=MATCH_MODE_GROUPS, groups=[group], unmatched=[rec3])

        active = build_match_active(result)
        assert active == {("L1", "t1"), ("L2", "t2"), ("L3", "t3")}

    def test_twin_anode_rows_coexist(self):
        """Both records of one lamp stay active — the old lamp_id-keyed
        dict evicted one of them (last-wins), dimming a row that DID
        participate in the match."""
        rec1 = TubeRecord(lamp_id="L1", timestamp="t1", an=1,
                          ia=50, s=8.0, r=20.0)
        rec2 = TubeRecord(lamp_id="L1", timestamp="t2", an=2,
                          ia=55, s=8.5, r=21.0)
        result = MatchResult(mode=MATCH_MODE_GROUPS, groups=[], unmatched=[rec1, rec2])
        active = build_match_active(result)
        assert ("L1", "t1") in active and ("L1", "t2") in active

    def test_similar_anchor_included(self):
        anchor = TubeRecord(lamp_id="A", timestamp="ta", an=1,
                            ia=44, s=11.0, r=30.0)
        cand = TubeRecord(lamp_id="B", timestamp="tb", an=1,
                          ia=43, s=11.0, r=30.0)
        result = MatchResult(
            mode=MATCH_MODE_SIMILAR,
            groups=[MatchGroup(number=1, records=[cand], delta=1.0)],
            unmatched=[], anchor=anchor)
        assert ("A", "ta") in build_match_active(result)


# ===========================================================================
# Plan box construction smoke tests
# ===========================================================================
#
# Construct a real ``HealthTab`` against a stub ``AppContext`` and verify
# the plan-box widgets exist with the right ranges/types.


class TestHealthTabPlanBoxConstruction:
    """The fields of the plan as the tab builds them."""

    def test_plan_target_ranges(self):
        """Target ranges match physical limits (Ua/Ug2 positive, Ug1 negative)."""
        tab = make_health_tab()
        assert tab.plan.ua_target.minimum() == 0.0
        assert tab.plan.ua_target.maximum() == 1000.0
        assert tab.plan.ug1_target.minimum() == -100.0
        assert tab.plan.ug1_target.maximum() == 0.0
        assert tab.plan.ug2_target.minimum() == 0.0
        assert tab.plan.ug2_target.maximum() == 1000.0

    def test_plan_emission_ratio_range(self):
        tab = make_health_tab()
        assert tab.plan.emission_ratio.minimum() == pytest.approx(0.1)
        assert tab.plan.emission_ratio.maximum() == pytest.approx(1.0)

    def test_plan_points_spinbox(self):
        from PySide6.QtWidgets import QSpinBox
        tab = make_health_tab()
        assert isinstance(tab.plan.points, QSpinBox)
        assert tab.plan.points.minimum() == 5
        assert tab.plan.points.maximum() == 21
        assert tab.plan.points.singleStep() == 2
        assert tab.plan.points.value() == 5

    def test_plan_repeats_spinbox(self):
        from PySide6.QtWidgets import QSpinBox
        tab = make_health_tab()
        assert isinstance(tab.plan.repeats, QSpinBox)
        assert tab.plan.repeats.minimum() == 1
        assert tab.plan.repeats.maximum() == 50
        assert tab.plan.repeats.value() == 5

    def test_ug2_mode_group_setup(self):
        """ug2 independent/track radios are mutually exclusive (button group)."""
        from PySide6.QtWidgets import QButtonGroup, QRadioButton
        tab = make_health_tab()
        assert isinstance(tab.plan.ug2_mode_group, QButtonGroup)
        assert isinstance(tab.plan.ug2_independent_radio, QRadioButton)
        assert isinstance(tab.plan.ug2_track_radio, QRadioButton)
        # Independent is default
        assert tab.plan.ug2_independent_radio.isChecked()
        assert not tab.plan.ug2_track_radio.isChecked()

    def test_ug2_offset_disabled_in_independent_mode(self):
        """ug2_offset is disabled until ug2_track radio is selected."""
        from PySide6.QtWidgets import QDoubleSpinBox
        tab = make_health_tab()
        assert isinstance(tab.plan.ug2_offset, QDoubleSpinBox)
        assert tab.plan.ug2_offset.minimum() == -100.0
        assert tab.plan.ug2_offset.maximum() == 100.0
        assert tab.plan.ug2_offset.value() == 0.0
        # Disabled because ug2_independent_radio is checked
        assert not tab.plan.ug2_offset.isEnabled()

    def test_ug2_offset_enables_when_track_selected(self):
        """Switching to ug2_track_radio enables ug2_offset."""
        tab = make_health_tab()
        tab.plan.ug2_track_radio.setChecked(True)
        assert tab.plan.ug2_offset.isEnabled()


class TestSWithNoRoomAboveThePoint:
    """S is measured at Ug1 ± δUg1 around the bias. Where the upper step would
    reach 0 V it is cut to the room there is or, with next to none, S is
    measured below the point alone: the plan says so and is good."""

    @pytest.mark.parametrize("ug1, delta, said_as, low, high", [
        (-3.0, 4.0, "narrower", -5.96, -0.04), (-2.0, 2.0, "narrower", -3.96, -0.04),
        (0.0, 0.5, "below", -1.0, 0.0), (0.0, 3.0, "below", -1.0, 0.0), (-8.0, 2.0, None, None, None)])
    def test_the_plan_says_where_and_may_be_run(self, ug1, delta, said_as, low, high):
        tab = tab_of_the_card(health_lamp())
        for field in (tab.plan.ua_target, tab.plan.ug2_target):     # (a step too wide for the tube is told of as such)
            field.setValue(80.0)
        tab.plan.ug1_target.setValue(ug1)
        tab.plan.delta_ug1.setValue(delta)
        assert tab._validate_plan() is True and tab.run.quick_btn.isEnabled()
        said = tab.plan.validation_label.toolTip()
        for one in ("narrower", "below"):
            begins = t(f"health.Plan_warn_s_{one}", low="\x00", high="\x00").split("\x00")[0]
            assert (begins in said) == (one == said_as)
        if said_as is not None:
            assert t(f"health.Plan_warn_s_{said_as}", low=f"{low:.2f}", high=f"{high:.2f}") in said


class TestAPlanTheTesterCannotCarryOut:
    """It gives 0…300 V and a bias of 24 V. Asked for more the output stops at
    its end, and the test failed once the tube was warm."""

    @pytest.mark.parametrize("fields, name, value", [
        ({"ua_target": 350.0}, "Ua", "350"),
        ({"ug2_target": 320.0}, "Ug2", "320"),
        ({"ug1_target": -30.0}, "Ug1", "-31"),
        # (the point itself is within reach, and a step of S is not)
        ({"ug1_target": -23.5}, "Ug1", "-24.5")])
    def test_is_refused_with_the_voltage_it_does_not_give(self, fields, name, value):
        tab = tab_of_the_card(health_lamp())
        tab.plan.delta_ug1.setValue(1.0)
        for field, volts in fields.items():
            getattr(tab.plan, field).setValue(volts)
        assert tab._validate_plan() is False and not tab.run.quick_btn.isEnabled()
        low, high = SET_LIMITS[name.lower()]
        assert tab.plan.validation_label.text() == t(
            "health.Plan_err_beyond", name=name, value=value, low=f"{low:g}", high=f"{high:g}")

    def test_the_screen_that_follows_the_anode_past_it_is_refused_too(self):
        tab = tab_of_the_card(health_lamp())
        tab.plan.ug2_track_radio.setChecked(True)
        tab.plan.ua_target.setValue(280.0)
        tab.plan.ug2_offset.setValue(40.0)
        assert tab._validate_plan() is False
        assert "Ug2 320" in tab.plan.validation_label.text()

    def test_no_card_offers_one(self):
        """A 6L6G is given at 350 V: its plan stands at what the tester has,
        and says that this is another point."""
        tab = make_health_tab(lamps=load_lamps())
        tab.refresh_lamps()
        for lamp in load_lamps():
            tab.tube_combo.setCurrentText(lamp.tube_type)
            tab._on_tube_changed(lamp.tube_type)
            assert tab._validate_plan() is True, lamp.tube_type
        tab.tube_combo.setCurrentText("6L6G")
        assert tab.plan.ua_target.value() == 300.0
        assert t("health.Plan_warn_off_reference", point="\x00").split("\x00")[0] in tab.plan.validation_label.toolTip()


class TestFindSimilarAnchor:
    """'Find similar' (latest) vs 'Find similar (this measurement)' (specific)."""

    def test_this_measurement_sets_anchor_timestamp(self):
        tab = make_health_tab()
        captured = []
        tab.matching.run = lambda cfg: captured.append(cfg)  # spy, skip real run
        entry = {"lamp_id": "L1", "timestamp": "2026-01-01T10:00:00",
                 "conditions": {"ug2_mode": TOPOLOGY_PENTODE}}
        tab.matching.find_similar(entry, this_measurement=True)
        assert tab.matching.anchor.lamp_id == "L1"
        assert tab.matching.anchor.timestamp == "2026-01-01T10:00:00"
        assert captured  # matching was triggered

    def test_default_find_similar_clears_anchor_timestamp(self):
        tab = make_health_tab()
        tab.matching.run = lambda cfg: None
        entry = {"lamp_id": "L2", "timestamp": "2026-02-02T00:00:00",
                 "conditions": {"ug2_mode": TOPOLOGY_PENTODE}}
        # First pin a specific measurement, then plain Find similar must clear it.
        tab.matching.find_similar(entry, this_measurement=True)
        assert tab.matching.anchor.timestamp == "2026-02-02T00:00:00"
        tab.matching.find_similar(entry)  # default = latest/best
        assert tab.matching.anchor.timestamp is None


class TestMatchAnchorUi:
    """Anchor plumbing between the history table and match_tubes."""

    def _entry(self, lid, ts, an=1, servo=False, ia=44.0, s=11.0, r=30.0,
               index=90.0):
        e = {
            "lamp_id": lid, "timestamp": ts, "name": "",
            "conditions": {"ua": 250.0, "ug1": -7.3, "ug2": 250.0,
                           "an": an, "ug2_mode": TOPOLOGY_PENTODE},
            "srk": {"s": s, "r": r, "ia_op": ia},
            "health": {"raw": {"ia_op": ia}, "index": index},
        }
        if servo:
            e["conditions"]["bias_servo"] = True
            e["health"]["raw"]["ia_plan_ma"] = ia - 5.0
            e["health"]["metrics"] = {"bias_shift_v": -0.5}
        return e

    def _spy_tab(self, monkeypatch, entries, result=None):
        from lm19.tube_matching import MatchResult
        from app import health_matching
        tab = make_health_tab()
        seen = {}

        def spy(spy_entries, **kw):
            seen.update(kw)
            return result if result is not None else MatchResult(
                mode=MATCH_MODE_SIMILAR, groups=[], unmatched=[])

        monkeypatch.setattr(health_matching, "match_tubes", spy)
        tab.history.shown = list(entries)
        return tab, seen

    def test_start_find_similar_forwards_anchor_kwargs(self, monkeypatch):
        # Call-site spy for the WHOLE anchor triple: a unit pin on
        # match_tubes cannot prove the caller forwards it (and anchor_an
        # was a dead parameter before — no caller ever passed it).
        e = self._entry("L1", "2026-01-01T10:00:00", an=2)
        tab, seen = self._spy_tab(monkeypatch, [e])
        tab.matching.find_similar(e, this_measurement=True)
        assert seen.get("anchor_lamp_id") == "L1"
        assert seen.get("anchor_timestamp") == "2026-01-01T10:00:00"
        assert seen.get("anchor_an") == 2
        assert seen.get("mode") == MATCH_MODE_SIMILAR

    def test_default_find_similar_forwards_an_without_timestamp(
            self, monkeypatch):
        e = self._entry("L1", "2026-01-01T10:00:00", an=2)
        tab, seen = self._spy_tab(monkeypatch, [e])
        tab.matching.find_similar(e)
        assert seen.get("anchor_an") == 2
        assert seen.get("anchor_timestamp") is None

    def test_anchor_error_reaches_the_summary(self, monkeypatch):
        from lm19.tube_matching import ANCHOR_ERR_NOT_FOUND, MatchResult
        e = self._entry("L1", "2026-01-01T10:00:00")
        res = MatchResult(mode=MATCH_MODE_SIMILAR, groups=[], unmatched=[],
                          anchor_error=ANCHOR_ERR_NOT_FOUND)
        tab, _seen = self._spy_tab(monkeypatch, [e], result=res)
        tab.matching.find_similar(e)
        assert (tab.match_panel.summary_info.text()
                == t("health.match_Anchor_missing"))

    def test_every_refusal_of_an_anchor_has_a_text(self):
        from app.health_matching import ANCHOR_ERROR_KEYS
        from lm19.tube_matching import MATCH_ANCHOR_ERRORS
        assert set(ANCHOR_ERROR_KEYS) == set(MATCH_ANCHOR_ERRORS)

    def test_anchor_row_marked_and_kept_active(self, monkeypatch):
        from PySide6.QtCore import Qt
        from lm19.tube_matching import MatchGroup, MatchResult, TubeRecord
        from app import health_history_table, health_matching
        from app.health_history import COL_GRP
        ea = self._entry("A", "2026-01-02T00:00:00")
        eb = self._entry("B", "2026-01-01T00:00:00")
        monkeypatch.setattr(health_history_table, "list_health_entries",
                            lambda tube_type: [ea, eb])
        tab = make_health_tab()
        tab.tube_combo.addItem("EL84")
        tab.tube_combo.setCurrentText("EL84")
        tab.history.reload()

        rec_a = TubeRecord(lamp_id="A", timestamp="2026-01-02T00:00:00",
                           an=1, ia=44.0, s=11.0, r=30.0)
        rec_b = TubeRecord(lamp_id="B", timestamp="2026-01-01T00:00:00",
                           an=1, ia=43.0, s=11.0, r=30.0)
        res = MatchResult(
            mode=MATCH_MODE_SIMILAR,
            groups=[MatchGroup(number=1, records=[rec_b], delta=1.0)],
            unmatched=[], anchor=rec_a)
        monkeypatch.setattr(health_matching, "match_tubes", lambda *a, **k: res)
        tab.matching.find_similar(ea)

        # The anchor row is an active pool member (undimmed, countable) …
        assert ("A", "2026-01-02T00:00:00") in tab.matching.taken
        # … and its Grp cell carries the reference marker.
        grp_texts = {}
        for row in range(tab.table.rowCount()):
            entry = tab.table.item(row, 0).data(Qt.ItemDataRole.UserRole)
            cell = tab.table.item(row, COL_GRP)
            grp_texts[entry["lamp_id"]] = cell.text() if cell else ""
        assert grp_texts["A"] == "★"
        assert grp_texts["B"].startswith("#1")

    def test_pool_total_counts_protocol_compatible_only(self, monkeypatch):
        from lm19.tube_matching import (
            MatchResult, TubeRecord, _conditions_key)
        servo1 = self._entry("S1", "2026-01-03T00:00:00", servo=True)
        servo2 = self._entry("S2", "2026-01-02T00:00:00", servo=True)
        fixed = self._entry("F1", "2026-01-01T00:00:00")
        rec = TubeRecord(lamp_id="S1", timestamp="2026-01-03T00:00:00",
                         an=1, ia=44.0, s=11.0, r=30.0)
        res = MatchResult(mode=MATCH_MODE_SIMILAR, groups=[], unmatched=[],
                          anchor=rec,
                          conditions_used=_conditions_key(servo1))
        tab, _seen = self._spy_tab(monkeypatch, [servo1, servo2, fixed],
                                   result=res)
        tab.matching.find_similar(servo1)
        # Under strict the fixed entry is not in the servo pool: the label
        # must say 2, not 3 — it must not promise lamps the pool never
        # admitted.
        assert (tab.match_panel.info_label.text()
                == t("health.match_Lamps_found", count=1, total=2))
        # Call-site pin for the conditions label: the servo flag of the
        # ACTUAL pool must reach set_conditions (a panel-level unit test
        # cannot prove the caller forwards it).
        assert (t("health.match_Cond_servo")
                in tab.match_panel.conditions_label.text())


class TestMatchPanelConditionsLabel:
    """The conditions label must expose the servo flag of the pool and
    hint at the servo-aware protocols under strict."""

    def test_servo_marker_and_strict_hint(self):
        from lm19.tube_matching import (
            MATCHING_PROTOCOL_SHARED, MATCHING_PROTOCOL_STRICT)
        tab = make_health_tab()
        panel = tab.match_panel
        panel.set_protocol(MATCHING_PROTOCOL_STRICT)
        panel.set_conditions(250.0, -7.3, 250.0, TOPOLOGY_PENTODE, servo=True)
        text = panel.conditions_label.text()
        assert t("health.match_Cond_servo") in text
        assert t("report.Cert_servo_strict") in text
        # shared protocol IS servo-aware — marker stays, hint goes.
        panel.set_protocol(MATCHING_PROTOCOL_SHARED)
        panel.set_conditions(250.0, -7.3, 250.0, TOPOLOGY_PENTODE, servo=True)
        text = panel.conditions_label.text()
        assert t("health.match_Cond_servo") in text
        assert t("report.Cert_servo_strict") not in text

    def test_fixed_pool_shows_no_servo_marker(self):
        tab = make_health_tab()
        panel = tab.match_panel
        panel.set_conditions(250.0, -7.3, 250.0, TOPOLOGY_PENTODE, servo=False)
        assert t("health.match_Cond_servo") not in panel.conditions_label.text()


class TestMeasurementPicks:
    """B3: a Sel-column pick is an INPUT of the match — entries are
    pre-filtered so the core's latest/best selector picks the pinned
    measurement, and the pick survives recalculation (the original bug:
    the click was overwritten by the very recalculation it triggered)."""

    def _entry(self, lid, ts, an=1, ia=44.0, ua=250.0, s=11.0,
               ug2_mode=TOPOLOGY_PENTODE):
        return {
            "lamp_id": lid, "timestamp": ts, "name": "",
            "conditions": {"ua": ua, "ug1": -7.3, "ug2": 250.0,
                           "an": an, "ug2_mode": ug2_mode},
            "srk": {"s": s, "r": 30.0, "ia_op": ia},
            "health": {"raw": {"ia_op": ia}, "index": 90.0},
        }

    def _l1_ia(self, result):
        for g in result.groups:
            for r in g.records:
                if r.lamp_id == "L1":
                    return r.ia
        for r in result.unmatched:
            if r.lamp_id == "L1":
                return r.ia
        return None

    def _tab(self, entries):
        tab = make_health_tab()
        tab.history.shown = list(entries)
        return tab

    def test_pick_reaches_the_match_and_survives_recalc(self):
        # Distinct ia values (48 vs 40) make the outcome observable.
        entries = [
            self._entry("L1", "2026-01-02T00:00:00", ia=48.0),
            self._entry("L1", "2026-01-01T00:00:00", ia=40.0),
            self._entry("L2", "2026-01-01T12:00:00", ia=41.0),
        ]
        tab = self._tab(entries)
        cfg = replace(tab.match_panel.get_config(), source="all")
        # Negative control: without a pick, latest wins.
        tab.matching.run(cfg)
        assert self._l1_ia(tab.matching.result) == 48.0
        # Pin the OLDER measurement; two consecutive runs must both
        # honour it — the second run is the survival pin.
        tab.matching.picks[(lamp_key("L1"), 1)] = "2026-01-01T00:00:00"
        tab.matching.run(cfg)
        assert self._l1_ia(tab.matching.result) == 40.0
        tab.matching.run(cfg)
        assert tab.matching.picks == {(lamp_key("L1"), 1): "2026-01-01T00:00:00"}
        assert self._l1_ia(tab.matching.result) == 40.0

    def test_sel_click_toggles_the_pick(self, monkeypatch):
        from PySide6.QtCore import Qt
        from app import health_history_table
        from app.health_history import COL_SEL
        entries = [
            self._entry("L1", "2026-01-02T00:00:00", ia=48.0),
            self._entry("L1", "2026-01-01T00:00:00", ia=40.0),
            self._entry("L2", "2026-01-01T12:00:00", ia=41.0),
        ]
        monkeypatch.setattr(health_history_table, "list_health_entries",
                            lambda tube_type: list(entries))
        tab = make_health_tab()
        tab.tube_combo.addItem("EL84")
        tab.tube_combo.setCurrentText("EL84")
        tab.history.reload()
        cfg = replace(tab.match_panel.get_config(), source="all")
        tab.matching.run(cfg)

        def _row_of(ts):
            for row in range(tab.table.rowCount()):
                e = tab.table.item(row, 0).data(Qt.ItemDataRole.UserRole)
                if isinstance(e, dict) and e.get("timestamp") == ts:
                    return row
            raise AssertionError(f"row {ts} not found")

        # First click pins the older measurement and re-runs the match…
        tab.matching._on_cell_clicked(_row_of("2026-01-01T00:00:00"), COL_SEL)
        assert tab.matching.picks == {(lamp_key("L1"), 1): "2026-01-01T00:00:00"}
        assert self._l1_ia(tab.matching.result) == 40.0
        # …second click on the same row unpins (rows re-sort per run,
        # so the row is located again by identity).
        tab.matching._on_cell_clicked(_row_of("2026-01-01T00:00:00"), COL_SEL)
        assert tab.matching.picks == {}
        assert self._l1_ia(tab.matching.result) == 48.0

    def test_pick_scoped_to_its_conditions_pool(self):
        # The pick must drop only same-pool siblings: the lamp's entry at
        # ANOTHER operating point stays (a pick acts within its pool).
        entries = [
            self._entry("L1", "2026-01-03T00:00:00", ia=48.0),           # pool A sibling
            self._entry("L1", "2026-01-01T00:00:00", ia=40.0),           # picked (pool A)
            self._entry("L1", "2026-01-02T00:00:00", ia=60.0, ua=300.0),  # pool B
        ]
        tab = self._tab(entries)
        tab.matching.picks[(lamp_key("L1"), 1)] = "2026-01-01T00:00:00"
        out = tab.matching.as_picked(list(entries))
        stamps = {e["timestamp"] for e in out}
        assert "2026-01-01T00:00:00" in stamps      # the pick itself
        assert "2026-01-02T00:00:00" in stamps      # other pool untouched
        assert "2026-01-03T00:00:00" not in stamps  # same-pool sibling dropped

    def test_stale_pick_ignored_with_warning(self, caplog):
        import logging
        entries = [self._entry("L1", "2026-01-02T00:00:00", ia=48.0)]
        tab = self._tab(entries)
        tab.matching.picks[(lamp_key("L1"), 1)] = "2099-01-01T00:00:00"
        with caplog.at_level(logging.WARNING):
            out = tab.matching.as_picked(list(entries))
        assert out == entries
        assert any("pick" in r.message.lower() for r in caplog.records)

    def test_this_measurement_anchor_wins_over_pick(self):
        # An explicit similar-mode anchor names an exact entry: it must
        # not be dropped by a pick on the same lamp.
        e_a = self._entry("L1", "2026-01-01T00:00:00", ia=40.0)
        e_b = self._entry("L1", "2026-01-02T00:00:00", ia=48.0)
        e_c = self._entry("L2", "2026-01-01T12:00:00", ia=41.0)
        tab = self._tab([e_b, e_a, e_c])
        tab.matching.picks[(lamp_key("L1"), 1)] = "2026-01-01T00:00:00"   # pick A
        tab.matching.find_similar(e_b, this_measurement=True)   # anchor B
        assert tab.matching.result.anchor is not None
        assert tab.matching.result.anchor.timestamp == "2026-01-02T00:00:00"

    def test_twin_anode_anchor_and_candidate_both_active(self):
        # The collision fix at tab level: anchor L1-An1 and its ranked
        # twin candidate L1-An2 are BOTH active rows (the lamp_id-keyed
        # dict used to evict one of them).
        e1 = self._entry("L1", "2026-01-04T00:00:00", an=1, ia=44.0)
        e2 = self._entry("L1", "2026-01-03T00:00:00", an=2, ia=43.5)
        e3 = self._entry("L2", "2026-01-02T00:00:00", an=1, ia=43.0)
        tab = self._tab([e1, e2, e3])
        tab.matching.find_similar(e1)
        assert ("L1", "2026-01-04T00:00:00") in tab.matching.taken
        assert ("L1", "2026-01-03T00:00:00") in tab.matching.taken
        assert ("L2", "2026-01-02T00:00:00") in tab.matching.taken

    def test_lamp_count_deduplicates_twin_anodes(self):
        e1 = self._entry("L1", "2026-01-04T00:00:00", an=1, ia=44.0)
        e2 = self._entry("L1", "2026-01-03T00:00:00", an=2, ia=43.5)
        e3 = self._entry("L2", "2026-01-02T00:00:00", an=1, ia=43.0)
        tab = self._tab([e1, e2, e3])
        cfg = replace(tab.match_panel.get_config(), source="all")
        tab.matching.run(cfg)
        # 3 active rows, 2 lamps — the label counts lamps.
        assert (tab.match_panel.info_label.text()
                == t("health.match_Lamps_found", count=2, total=3))

    def test_pool_total_follows_anchor_mode_not_panel(self):
        from lm19.constants import TOPOLOGY_TRIODE_CONNECTED
        # A specific anchor may sit in ANOTHER ug2_mode than the panel's
        # tube-mode combo: the "of M" total must count the anchor's pool
        # (2 TC entries), not "0 of the panel's mode".
        tc_a = self._entry("L1", "2026-01-04T00:00:00", ia=44.0,
                           ug2_mode=TOPOLOGY_TRIODE_CONNECTED)
        tc_b = self._entry("L2", "2026-01-03T00:00:00", ia=43.0,
                           ug2_mode=TOPOLOGY_TRIODE_CONNECTED)
        p_c = self._entry("L3", "2026-01-02T00:00:00", ia=42.0)
        p_d = self._entry("L4", "2026-01-01T00:00:00", ia=41.0)
        tab = self._tab([tc_a, tc_b, p_c, p_d])
        from app.health_matching import Anchor
        tab.matching.anchor = Anchor("L1", 1, "2026-01-04T00:00:00")
        cfg = replace(tab.match_panel.get_config(), source="all", mode=MATCH_MODE_SIMILAR, tube_mode=TOPOLOGY_PENTODE)
        tab.matching.run(cfg)
        assert (tab.match_panel.info_label.text()
                == t("health.match_Lamps_found", count=2, total=2))


class TestHideInactiveFilter:
    """entry_matches_filter hide_inactive branch — previously untested;
    membership is by ROW identity (lamp, timestamp)."""

    def _entry(self, lid="L1", ts="t1"):
        return {"lamp_id": lid, "timestamp": ts, "name": "",
                "conditions": {}, "health": {}}

    def test_active_row_visible(self):
        assert entry_matches_filter(
            self._entry("L1", "t1"), match_active={("L1", "t1")},
            hide_inactive=True) is True

    def test_same_lamp_other_measurement_hidden(self):
        # Discriminates a lamp-only membership check: the lamp IS active
        # via another measurement, but THIS row is not.
        assert entry_matches_filter(
            self._entry("L1", "t2"), match_active={("L1", "t1")},
            hide_inactive=True) is False

    def test_flag_off_shows_everything(self):
        assert entry_matches_filter(
            self._entry("L1", "t2"), match_active={("L1", "t1")},
            hide_inactive=False) is True

    def test_empty_active_set_hides_nothing(self):
        assert entry_matches_filter(
            self._entry("L1", "t2"), match_active=set(),
            hide_inactive=True) is True


class TestMatchPanelAlgorithm:
    """Pair-matching algorithm dropdown — UI + config wiring."""

    def test_default_algorithm_is_greedy(self):
        tab = make_health_tab()
        # AppConfig default is "greedy"; MatchPanel.set_algorithm picked it up
        assert tab.match_panel.algorithm_combo.currentData() == PAIR_ALGORITHM_GREEDY

    def test_get_config_includes_algorithm(self):
        tab = make_health_tab()
        cfg = tab.match_panel.get_config()
        assert cfg.algorithm == PAIR_ALGORITHM_GREEDY

    def test_set_algorithm_changes_selection(self):
        tab = make_health_tab()
        tab.match_panel.set_algorithm(PAIR_ALGORITHM_OPTIMAL)
        assert tab.match_panel.algorithm_combo.currentData() == PAIR_ALGORITHM_OPTIMAL
        # And the new value appears in get_config
        assert tab.match_panel.get_config().algorithm == PAIR_ALGORITHM_OPTIMAL

    def test_set_algorithm_ignores_unknown(self, caplog):
        """Unknown algorithm string from corrupt config → keep current
        selection, and say so."""
        import logging
        tab = make_health_tab()
        initial = tab.match_panel.algorithm_combo.currentData()
        with caplog.at_level(logging.WARNING):
            tab.match_panel.set_algorithm("xyz_nonsense")
        assert tab.match_panel.algorithm_combo.currentData() == initial
        assert any("xyz_nonsense" in record.getMessage()
                   for record in caplog.records
                   if record.levelno >= logging.WARNING)

    def test_appconfig_default_matches_match_panel_default(self):
        """AppConfig().health_matching_algorithm must be a valid MatchPanel option.

        Catches regressions where the global default drifts out of sync
        with the UI dropdown options.
        """
        tab = make_health_tab()
        default = AppConfig().health_matching_algorithm
        idx = tab.match_panel.algorithm_combo.findData(default)
        assert idx >= 0, (
            f"AppConfig default {default!r} is not a MatchPanel option"
        )


class TestMatchPanelProtocol:
    """Matching-protocol dropdown — UI + config wiring + call-site."""

    def test_combo_covers_the_registry(self):
        # Completeness from the source of truth: every protocol in the
        # registry is a combo item and nothing else is.
        from lm19.tube_matching import MATCHING_PROTOCOLS
        tab = make_health_tab()
        combo = tab.match_panel.protocol_combo
        items = {combo.itemData(i) for i in range(combo.count())}
        assert items == set(MATCHING_PROTOCOLS)
        assert combo.count() == len(MATCHING_PROTOCOLS)

    def test_default_protocol_is_strict_from_config(self):
        from lm19.tube_matching import MATCHING_PROTOCOL_STRICT
        tab = make_health_tab()
        assert (tab.match_panel.protocol_combo.currentData()
                == MATCHING_PROTOCOL_STRICT)
        default = AppConfig().health_matching_protocol
        assert tab.match_panel.protocol_combo.findData(default) >= 0

    def test_get_config_includes_protocol(self):
        from lm19.tube_matching import MATCHING_PROTOCOL_SHARED
        tab = make_health_tab()
        tab.match_panel.set_protocol(MATCHING_PROTOCOL_SHARED)
        assert (tab.match_panel.get_config().protocol
                == MATCHING_PROTOCOL_SHARED)

    def test_set_protocol_ignores_unknown(self, caplog):
        import logging
        tab = make_health_tab()
        initial = tab.match_panel.protocol_combo.currentData()
        with caplog.at_level(logging.WARNING):
            tab.match_panel.set_protocol("xyz_nonsense")
        assert tab.match_panel.protocol_combo.currentData() == initial
        assert any("xyz_nonsense" in record.getMessage()
                   for record in caplog.records
                   if record.levelno >= logging.WARNING)

    def test_individual_greys_out_ia_weight(self):
        from lm19.tube_matching import (
            MATCHING_PROTOCOL_INDIVIDUAL, MATCHING_PROTOCOL_STRICT)
        tab = make_health_tab()
        assert tab.match_panel.weight_ia_spin.isEnabled()
        tab.match_panel.set_protocol(MATCHING_PROTOCOL_INDIVIDUAL)
        assert not tab.match_panel.weight_ia_spin.isEnabled()
        # The tooltip must explain WHY the knob is dead...
        assert (tab.match_panel.weight_ia_spin.toolTip()
                == t("tip.Health_match_weight_ia_ignored"))
        tab.match_panel.set_protocol(MATCHING_PROTOCOL_STRICT)
        assert tab.match_panel.weight_ia_spin.isEnabled()
        # ...and swap back when the knob comes alive again.
        assert (tab.match_panel.weight_ia_spin.toolTip()
                == t("tip.Health_match_weight_ia"))

    def test_run_matching_passes_protocol_and_gates(self, monkeypatch):
        # Call-site spy: the panel's protocol and BOTH config thresholds
        # must reach match_tubes (a unit pin on match_tubes alone cannot
        # prove the caller forwards them).
        from lm19.tube_matching import (
            MATCHING_PROTOCOL_SHARED, MatchResult)
        from app import health_matching
        tab = make_health_tab()
        seen = {}

        def spy(entries, **kw):
            seen.update(kw)
            return MatchResult(mode=MATCH_MODE_GROUPS, groups=[], unmatched=[])

        monkeypatch.setattr(health_matching, "match_tubes", spy)
        tab.history.shown = [
            {"lamp_id": "L1", "timestamp": "2026-01-01T00:00:00",
             "conditions": {"ua": 250.0, "ug1": -7.3, "ug2": 250.0,
                            "an": 1, "ug2_mode": TOPOLOGY_PENTODE},
             "srk": {"s": 11.0, "r": 30.0, "ia_op": 46.0},
             "health": {"raw": {"ia_op": 46.0}, "index": 90.0}},
        ]
        cfg = replace(tab.match_panel.get_config(), protocol=MATCHING_PROTOCOL_SHARED, source="all")
        tab.matching.run(cfg)
        assert seen.get("protocol") == MATCHING_PROTOCOL_SHARED
        app_cfg = tab.ctx.get_app_config()
        assert (seen.get("max_iq_imbalance_pct")
                == app_cfg.health_matching_max_iq_imbalance_pct)
        assert (seen.get("bias_adjust_range_pct")
                == app_cfg.health_matching_bias_adjust_range_pct)

    def test_group_header_shows_iq_imbalance(self):
        # shared_bias groups carry δIq — the summary header must print it.
        from lm19.tube_matching import MatchGroup, MatchResult, TubeRecord
        tab = make_health_tab()
        rec = TubeRecord(lamp_id="A", timestamp="", an=1,
                         ia=44.0, s=11.0, r=30.0)
        rec2 = TubeRecord(lamp_id="B", timestamp="", an=1,
                          ia=46.0, s=11.0, r=30.0)
        result = MatchResult(
            mode=MATCH_MODE_GROUPS,
            groups=[MatchGroup(number=1, records=[rec, rec2], delta=1.0,
                               iq_imbalance_ma=2.0)],
            unmatched=[])
        tab.match_panel.set_result(result)
        layout = tab.match_panel._groups_layout
        texts = []
        for i in range(layout.count()):
            w = layout.itemAt(i).widget()
            if w is not None:
                texts.append(w.text())
        joined = "\n".join(texts)
        assert "2.0" in joined and "δIq" in joined


class TestStepsLiveView:
    """Live/history mode of the measurement-points table.

    Invariants: live points render under their OWN step tags (per-index
    writes into planned rows would make servo probes vanish from the
    live table), and clicking a history entry mid-test must never
    hijack the table for good — the Live button returns the buffered
    process view."""

    def _live_pt(self, step, ia=40.0, ug1=-7.3):
        return {"event": HEALTH_EVENT_LIVE_POINT,
                "point": {"ua": 250.0, "ug1": ug1, "ug2": 250.0,
                          "uh": 6.3, "ih": 0.3, "ia": ia, "ig2": 4.0,
                          "step": step}}

    def _running_tab(self):
        tab = make_health_tab()
        tab.run.goes_on = True
        tab.steps.shows_the_test = True
        tab.steps.points = []
        tab.steps.planned = [
            {"step": "OP", "ua": 250.0, "ug1": -7.3, "ug2": 250.0},
            {"step": "S-1", "ua": 250.0, "ug1": -8.1, "ug2": 250.0},
        ]
        return tab

    def _select_history_entry(self, tab):
        from PySide6.QtWidgets import QTableWidgetItem
        from PySide6.QtCore import Qt
        item = QTableWidgetItem("x")
        item.setData(Qt.ItemDataRole.UserRole, {
            "measurement_points": [
                {"ua": 200.0, "ug1": -5.0, "ug2": 200.0, "ia": 30.0,
                 "ig2": 3.0, "step": "op"}]})
        tab.table.setRowCount(1)
        tab.table.setItem(0, 0, item)
        tab.table.setCurrentCell(0, 0)  # fires itemSelectionChanged

    def test_servo_probes_render_under_their_own_tags(self):
        tab = self._running_tab()
        tab.run._on_progress(self._live_pt("op"))
        tab.run._on_progress(self._live_pt("bias_servo", ia=44.0))
        names = [tab.steps.table.item(r, 0).text()
                 for r in range(tab.steps.table.rowCount())]
        # The planned point inherits the PLAN's localized row name...
        assert names[0] == "✓ OP", names
        # ...while the unplanned servo probe has a name of its own.
        assert names[1] == "✓ " + t("health.step_servo_probe"), names

    def test_the_plan_is_coloured_by_what_its_steps_are_of(self):
        """... and not by their names, which are in the language of the user."""
        tab = self._running_tab()
        colour_of = {STEP_OP: HEALTH_STEP_OP, STEP_S: HEALTH_STEP_SRK, STEP_R: HEALTH_STEP_SRK,
                     STEP_SG2: HEALTH_STEP_SRK, STEP_EMISSION_100: HEALTH_STEP_EMISSION_100,
                     STEP_EMISSION_80: HEALTH_STEP_EMISSION_80}
        tab.steps.show_the_plan([{"step": f"row {number}", "of": of} for number, of in enumerate(colour_of)])
        shown = [tab.steps.table.item(row, 0).background().color() for row in range(len(colour_of))]
        assert shown == list(colour_of.values()) and len(set(map(QColor.name, shown))) == 4

    def test_the_steps_to_come_go_where_the_servo_has_put_the_grid(self):
        """They stood at the bias of the plan, 0.9 V beside those taken."""
        def biases(tab):
            return [float(tab.steps.table.item(row, StepsColumn.UG1).text())
                    for row in range(len(tab.steps.points), tab.steps.table.rowCount())]

        tab = self._running_tab()
        tab.run._on_progress(self._live_pt("op"))
        assert biases(tab) == [-8.1]
        tab.run._on_progress(self._live_pt("bias_servo", ia=48.0))
        tab.run._on_progress({"event": HEALTH_EVENT_BIAS_SERVO_ACCEPT, "bias_shift_v": -0.9})
        assert biases(tab) == [pytest.approx(-9.0)]
        # ... and the next test begins at the plan
        tab.steps.begin()
        tab.run._on_progress(self._live_pt("op"))
        assert biases(tab) == [-8.1]

    def test_planned_live_row_inherits_plan_details(self):
        tab = self._running_tab()
        tab.steps.planned[0]["details"] = "plan says so"
        tab.run._on_progress(self._live_pt("op"))
        assert tab.steps.table.item(0, 10).text() == "plan says so"
        # (the last column cuts the words of a sweep that goes on down)
        assert tab.steps.table.item(0, 10).toolTip() == "plan says so"

    def test_servo_probe_details_show_the_deviation(self):
        tab = self._running_tab()
        pt = self._live_pt("bias_servo", ia=44.0)
        pt["point"]["ref_ia"] = 48.0
        tab.run._on_progress(pt)
        expected = t("health.Detail_servo_probe", ref="48.0", delta="-4.0")
        assert tab.steps.table.item(0, 10).text() == expected

    def test_history_view_renders_servo_details_identically(self):
        tab = make_health_tab()
        tab.steps.show_a_record([
            {"ua": 250.0, "ug1": -6.4, "ia": 44.0, "ig2": 4.0,
             "step": "bias_servo", "ref_ia": 48.0},
            {"ua": 250.0, "ug1": -6.4, "ia": 47.9, "ig2": 4.0,
             "step": STEP_BIAS_SERVO_OP, "bias_shift_v": -0.9},
            {"ua": 250.0, "ug1": -7.3, "ia": 40.0, "ig2": 4.0,
             "step": STEP_BIAS_SERVO_RESTORE},
        ])
        assert (tab.steps.table.item(0, 10).text()
                == t("health.Detail_servo_probe", ref="48.0", delta="-4.0"))
        assert (tab.steps.table.item(1, 10).text()
                == t("health.Detail_servo_op", shift="-0.90"))
        assert (tab.steps.table.item(2, 10).text()
                == t("health.Detail_servo_restore"))

    def test_plain_point_details_stay_empty(self):
        tab = make_health_tab()
        tab.steps.show_a_record([
            {"ua": 250.0, "ug1": -8.1, "ia": 30.0, "ig2": 3.0,
             "step": "srk_s1"}])
        assert tab.steps.table.item(0, 10).text() == "—"

    def test_servo_probes_do_not_consume_plan_slots(self):
        tab = self._running_tab()
        tab.run._on_progress(self._live_pt("op"))
        tab.run._on_progress(self._live_pt("bias_servo", ia=44.0))
        tab.run._on_progress(self._live_pt("bias_servo", ia=46.0))
        # 3 live rows + the S-1 plan row still previewed (only "op"
        # consumed a plan slot).
        assert tab.steps.table.rowCount() == 4
        assert "S-1" in tab.steps.table.item(3, 0).text()

    def test_history_click_switches_and_live_button_returns(self):
        tab = self._running_tab()
        tab.run._on_progress(self._live_pt("op"))
        self._select_history_entry(tab)
        assert tab.steps.shows_the_test is False
        assert not tab.steps.live_btn.isHidden()
        # Live points arriving now must NOT repaint the history view...
        tab.run._on_progress(self._live_pt("bias_servo", ia=44.0))
        assert tab.steps.table.rowCount() == 1
        # ...but they land in the buffer and return with the button.
        tab.steps.live_btn.click()
        assert tab.steps.shows_the_test is True
        assert tab.steps.live_btn.isHidden()
        names = [tab.steps.table.item(r, 0).text()
                 for r in range(tab.steps.table.rowCount())]
        assert "✓ " + t("health.step_servo_probe") in names

    def test_history_click_while_idle_shows_no_live_button(self):
        tab = make_health_tab()
        tab.run.goes_on = False
        self._select_history_entry(tab)
        assert tab.steps.live_btn.isHidden()

    def test_new_run_resets_buffer_and_forces_live_view(self, monkeypatch):
        # Call-site pin on _launch_health_worker: a stale buffer or a
        # sticky history mode would leak the previous run into the new
        # one. The worker itself is stubbed out.
        from app import health_run

        class _WorkerStub:
            def __init__(self, **kw):
                self.progress = MagicMock()
                self.finished_result = MagicMock()
                self.failed = MagicMock()
                self.protection_triggered = MagicMock()
                self.finished = MagicMock()

            def start(self):
                pass

        monkeypatch.setattr(health_run, "HealthWorker", _WorkerStub)
        tab = make_health_tab()
        tab.steps.points = [{"step": "op"}]
        tab.steps.shows_the_test = False
        tab.run.goes_on = False
        tab.steps.live_btn.setVisible(True)
        lamp = MagicMock()
        lamp.warmup_s = 60
        tab._launch_health_worker(client=MagicMock(), lamp=lamp,
                                  lamp_id="L1", name="n", ref=None)
        assert tab.steps.points == []
        assert tab.run.goes_on is True
        assert tab.steps.shows_the_test is True
        assert tab.steps.live_btn.isHidden()

    def test_cleanup_hides_the_live_button(self):
        tab = self._running_tab()
        self._select_history_entry(tab)
        assert not tab.steps.live_btn.isHidden()
        tab.run._clean_up()
        assert tab.run.goes_on is False
        assert tab.steps.live_btn.isHidden()

    def test_refresh_planned_info_populates_the_plan_buffer(self):
        # Call-site pin: _planned_steps is filled by exactly one
        # production path (_refresh_planned_info -> _show_steps_plan).
        # Every other live-view test sets the field by hand, so without
        # this pin dropping the store would silently empty the plan tail
        # and the plan-name inheritance in the real flow.
        lamp = health_lamp()
        tab = make_health_tab()
        tab.ctx.get_lamps = lambda: [lamp]
        tab.tube_combo.addItem(lamp.tube_type)
        tab.tube_combo.setCurrentIndex(tab.tube_combo.count() - 1)
        tab.steps.planned = []
        tab._refresh_planned_info()
        assert tab.steps.planned, "plan buffer must be populated"
        assert tab.steps.table.rowCount() == len(tab.steps.planned)

    def test_accept_event_retags_the_last_servo_row(self):
        from lm19.health import STEP_BIAS_SERVO_OP
        tab = self._running_tab()
        tab.run._on_progress(self._live_pt("op"))
        pt = self._live_pt("bias_servo", ia=44.0)
        pt["point"]["ref_ia"] = 48.0
        tab.run._on_progress(pt)
        tab.run._on_progress({"event": HEALTH_EVENT_BIAS_SERVO_ACCEPT, "ug1": -7.3,
                          "ia_ma": 44.0, "bias_shift_v": -0.9})
        # The buffered probe became the OP row...
        assert tab.steps.points[-1]["step"] == STEP_BIAS_SERVO_OP
        # ...and the rendered row shows the OP tag and the shift.
        name = tab.steps.table.item(1, 0).text()
        assert name == "✓ " + t("health.step_servo_op")
        assert (tab.steps.table.item(1, 10).text()
                == t("health.Detail_servo_op", shift="-0.90"))

    def test_accept_event_in_history_mode_updates_buffer_only(self):
        from lm19.health import STEP_BIAS_SERVO_OP
        tab = self._running_tab()
        tab.run._on_progress(self._live_pt("bias_servo", ia=44.0))
        self._select_history_entry(tab)
        tab.run._on_progress({"event": HEALTH_EVENT_BIAS_SERVO_ACCEPT, "ug1": -7.3,
                          "ia_ma": 44.0, "bias_shift_v": -0.9})
        assert tab.steps.table.rowCount() == 1, "history view untouched"
        assert tab.steps.points[-1]["step"] == STEP_BIAS_SERVO_OP

    def test_full_chain_details_from_a_real_run(self):
        # Producer-to-UI chain in ONE test: the dict run_health_test
        # actually saves renders the servo Details — a key rename on
        # either side cannot stay green behind matching synthetic
        # fixtures.
        from lm19.health import (
            run_health_test, BIAS_SERVO_OK, STEP_BIAS_SERVO_OP)
        from lm19.calibration import CalibrationData
        client = FakeClient()
        client.state["Ua"] = 250
        client.state["Ug2"] = 250
        m = run_health_test(
            client=client, lamp=health_lamp(), cfg=health_config(),
            calibration=CalibrationData(), lamp_id="L1", name="chain",
            reference_mode="type",
            reference={"reference": {"ia": 34.0, "s": 11.0,
                                     "r": 40.0, "k": 19.0}},
            emission_enabled=False, warmup_s=1,
            measurement_plan={
                "op": {"ua": 250.0, "ug1": -7.0, "ug2": 250.0,
                       "uh": 6.3, "ih": 0.0},
                "srk": {"delta_ua": 25, "delta_ug1": 0.84, "points": 5,
                        "repeats": 1},
                "bias_servo": {"enabled": True},
            },
        )
        servo = m["health"]["bias_servo"]
        assert servo["status"] == BIAS_SERVO_OK
        tab = make_health_tab()
        tab.steps.show_a_record(m["measurement_points"])
        details_by_step = {}
        for row in range(tab.steps.table.rowCount()):
            step = tab.steps.table.item(row, 0).text()
            details_by_step.setdefault(step, []).append(
                tab.steps.table.item(row, 10).text())
        op_details = details_by_step.get(t("health.step_servo_op"), [])
        shift = m["health"]["metrics"]["bias_shift_v"]
        expected = t("health.Detail_servo_op", shift=f"{shift:+.2f}")
        assert op_details == [expected]


class TestHistoryConditionsToggle:
    """History table OP-condition columns (Ua/Ug1/Ug2) hidden by default,
    revealed via the ``Show conditions`` checkbox in the filter row."""

    def test_condition_columns_hidden_by_default(self):
        from app.health_columns import CONDITION_COLUMNS
        tab = make_health_tab()
        for col in CONDITION_COLUMNS:
            assert tab.table.isColumnHidden(col), (
                f"col {col} (Ua/Ug1/Ug2) must be hidden by default"
            )

    def test_checkbox_unchecked_by_default(self):
        tab = make_health_tab()
        assert not tab.history.show_conditions_chk.isChecked()

    def test_toggle_shows_condition_columns(self):
        from app.health_columns import CONDITION_COLUMNS
        tab = make_health_tab()
        tab.history.show_conditions_chk.setChecked(True)
        for col in CONDITION_COLUMNS:
            assert not tab.table.isColumnHidden(col), (
                f"col {col} must be visible when checkbox is on"
            )

    def test_toggle_hides_again(self):
        from app.health_columns import CONDITION_COLUMNS
        tab = make_health_tab()
        tab.history.show_conditions_chk.setChecked(True)
        tab.history.show_conditions_chk.setChecked(False)
        for col in CONDITION_COLUMNS:
            assert tab.table.isColumnHidden(col)


class TestTheTableAndTheBarOfATestUnderWay:

    def test_the_steps_to_come_keep_the_colours_of_the_plan(self, qapp):
        """The word a step is called by in the table says nothing of what it
        is of: the points of S lost their colour once there were more than
        two of them."""
        lamp = health_lamp()
        tab = make_health_tab(lamps=[lamp], tube_type=lamp.tube_type)

        def colours() -> List[str]:
            return [tab.steps.table.item(row, 0).background().color().name()
                    for row in range(tab.steps.table.rowCount())]

        tab.steps.show_the_plan([
            {"step": name, "of": of, "ua": 250.0, "ug1": -7.3, "ug2": 250.0} for name, of in (
                ("OP", STEP_OP), ("S1", STEP_S), ("S2", STEP_S), ("R-", STEP_R), ("one more", ""))])
        planned = colours()
        assert planned[1] == planned[2] == HEALTH_STEP_SRK.name() != planned[4]
        tab.steps.points = [{"step": STEP_OP, "ua": 250.0, "ug1": -7.3, "ug2": 250.0, "ia": 48.0}]
        tab.steps.show_the_test()
        assert colours()[1:] == planned[1:]

    def test_the_bar_goes_up_from_phase_to_phase(self, qapp):
        tab = make_health_tab()
        tab.run.goes_on = True
        stood = []
        for phase in (HEALTH_PHASE_OP, HEALTH_PHASE_SRK, HEALTH_PHASE_UH80):
            tab.run._on_progress({"event": HEALTH_EVENT_STEP, "step": phase})
            stood.append(tab.run.progress.value())
        assert stood == [HEALTH_PROGRESS_OP, HEALTH_PROGRESS_SRK, HEALTH_PROGRESS_UH80] == sorted(stood)

    def test_the_bar_never_goes_back(self, qapp):
        """A test with a sweep of its heater: from 80 % it fell to 0 with the
        wait for the first level, and to 0 again with every other."""
        tab = make_health_tab()
        tab.run.goes_on = True
        waits = [{"event": HEALTH_EVENT_UH80_STABILIZING, "elapsed_s": s, "t_max_s": 60, "eta_s": 60 - s}
                 for s in (0, 20, 45)]
        told = [{"event": HEALTH_EVENT_STEP, "step": HEALTH_PHASE_OP},
                *({"event": HEALTH_EVENT_OP_RAMP, "step_idx": n, "total_steps": 6, "ug1": -10.0, "target_ug1": -7.3,
                   "ua": 250.0, "ug2": 250.0, "ia_ma": 10.0, "uh": 6.3, "ih": 0.76} for n in range(1, 7)),
                {"event": HEALTH_EVENT_STEP, "step": HEALTH_PHASE_SRK},
                *({"event": HEALTH_EVENT_SRK_PROGRESS, "done": n, "total": 7} for n in range(1, 8)),
                {"event": HEALTH_EVENT_STEP, "step": HEALTH_PHASE_UH80}, *waits, *waits]
        stood = []
        for event in told:
            tab.run._on_progress(event)
            stood.append(tab.run.progress.value())
        assert stood == sorted(stood) and stood[-1] < 100
        # ... and moves within each of the phases
        assert len(set(stood)) >= len(told) - len(waits) - 3

    def test_a_phase_is_called_by_words(self, qapp):
        """("Progress: srk", in every language.) Each that a test goes
        through has its own."""
        phases = {value for name, value in vars(health_events).items() if name.startswith("HEALTH_PHASE_")}
        assert len(phases) == 3
        tab = make_health_tab()
        tab.run.goes_on = True
        said = set()
        for phase in phases:
            tab.run._on_progress({"event": HEALTH_EVENT_STEP, "step": phase})
            said.add(tab.run.progress_label.text())
        assert said == {t("health.Progress_step", step=t(f"health.phase_{phase}")) for phase in phases}
        assert not said & {t("health.Progress_step", step=phase) for phase in phases}


class TestHistoryDiskVsFilter:
    """The history disk read (list_health_entries — every JSON of
    the tube type) must be separated from the display filter. Lamp ID
    keystrokes and filter-dropdown changes only re-apply the cached
    filter; they must NOT re-read the disk."""

    def _tab_with_spy(self, monkeypatch):
        from app import health_history_table
        calls = {"n": 0}
        entries = [
            {"lamp_id": "A", "tube_type": "EL84", "timestamp": "2026-01-01",
             "conditions": {"ug2_mode": TOPOLOGY_PENTODE}, "health": {"index": 80}},
            {"lamp_id": "B", "tube_type": "EL84", "timestamp": "2026-01-02",
             "conditions": {"ug2_mode": TOPOLOGY_PENTODE}, "health": {"index": 70}},
        ]

        def spy(tube_type):
            calls["n"] += 1
            return list(entries)
        monkeypatch.setattr(health_history_table, "list_health_entries", spy)
        tab = make_health_tab()
        # tube_combo is not editable — inject and select an item.
        tab.tube_combo.addItem("EL84")
        tab.tube_combo.setCurrentText("EL84")
        return tab, calls

    def test_reload_history_reads_disk(self, monkeypatch):
        tab, calls = self._tab_with_spy(monkeypatch)
        calls["n"] = 0
        tab.history.reload()
        assert calls["n"] == 1
        assert len(tab.history.entries) == 2
        assert tab.table.rowCount() == 2, (
            "reload must also RENDER the cached entries")

    def test_lamp_id_keystroke_does_not_read_disk(self, monkeypatch):
        """Typed into the field itself: the rows are filtered once it is
        typed, and no key goes through the files."""
        tab, calls = self._tab_with_spy(monkeypatch)
        tab.history.reload()          # prime the cache
        calls["n"] = 0
        filtered = []
        monkeypatch.setattr(tab.history, "fill",
                            lambda: filtered.append(tab.lamp_panel.lamp_id()))
        tab.lamp_id_edit.clear()
        filtered.clear()
        QTest.keyClicks(tab.lamp_id_edit, "EL84")
        assert filtered == []
        wait_for(lambda: filtered)          # (typed: the pause is over)
        assert filtered == ["EL84"]
        assert calls["n"] == 0, (
            "Lamp ID keystrokes must not re-read the history from disk")

    def test_filter_dropdown_does_not_read_disk(self, monkeypatch):
        """Exercises the WIRING, not just the method: changing the filter
        combo index must route through _apply_history_filter (no disk),
        not reload_history. A direct method call would miss a wrong
        signal connection (checklist: call-site != function)."""
        tab, calls = self._tab_with_spy(monkeypatch)
        tab.history.reload()          # primes cache + populates combo
        assert tab.history.filter_lamp_combo.count() >= 2
        calls["n"] = 0
        # user picks a specific lamp in the filter dropdown
        idx = tab.history.filter_lamp_combo.findData("A")
        assert idx >= 0
        tab.history.filter_lamp_combo.setCurrentIndex(idx)
        assert calls["n"] == 0, (
            "changing the filter dropdown must not re-read the disk")

    def test_filter_still_narrows_rows(self, monkeypatch):
        """Negative control: the split must not break filtering."""
        tab, calls = self._tab_with_spy(monkeypatch)
        tab.history.reload()
        idx = tab.history.filter_lamp_combo.findData("A")
        assert idx >= 0
        tab.history.filter_lamp_combo.setCurrentIndex(idx)
        assert [e["lamp_id"] for e in tab.history.shown] == ["A"]
        assert tab.table.rowCount() == 1


class TestSaveFailureVisibility:
    """A failed save_health_measurement must not silently discard
    the finished measurement — the label already says "Completed"; the
    user is asked what to do with it (``app.save_recovery``), and the
    in-memory result stays."""

    def test_on_finished_save_oserror_shows_dialog_keeps_result(
            self, monkeypatch):
        from unittest.mock import MagicMock
        tab = make_health_tab()
        shown = []
        monkeypatch.setattr(
            "app.health_tab.save_health_measurement",
            MagicMock(side_effect=OSError("disk full")))
        monkeypatch.setattr(
            "app.save_recovery._ask_recovery",
            lambda *a, **k: (shown.append(a), "close")[1])
        # keep the test hermetic: no reads/writes of user data dirs
        monkeypatch.setattr(tab.history, "reload", lambda: None)
        monkeypatch.setattr(
            "app.health_references.load_personal_baseline", lambda *a: {"stub": 1})
        measurement = {"tube_type": "EL84", "lamp_id": "L1",
                       "timestamp": "t", "name": "n",
                       "measurement_points": [], "conditions": {}}
        tab.run._on_finished(measurement)   # must not raise
        assert shown, "save failure did not reach the user"
        assert tab.result.measurement is measurement


class TestOpRampLiveHeater:
    """Call-site pin: the op_ramp handler must forward the heater channel.

    The event carries uh/ih (pinned in test_health_protection.py), but a
    handler that rebuilds a partial point without them leaves the live
    panel showing the previous value at best — and, before the optional-key
    guard in LivePanel, a false "Uh = 0". The function-level pin on
    LivePanel does not prove that its caller passes the heater through.
    """

    @staticmethod
    def _op_ramp_event(**overrides):
        evt = {
            "event": HEALTH_EVENT_OP_RAMP,
            "step_idx": 3, "total_steps": 17,
            "ug1": -10.0, "target_ug1": -7.0, "start_ug1": -24.0,
            "ua": 250.0, "ug2": 250.0,
            "uh": 6.3, "ih": 0.76,
            "ia_ma": 20.0, "ig2_ma": 2.0,
            "pa_w": 5.0, "pg2_w": 0.5,
        }
        evt.update(overrides)
        return evt

    def test_op_ramp_updates_heater_labels_from_event(self):
        tab = make_health_tab()
        tab.run.goes_on = True  # progress is shown only in a test
        tab.live_panel.set_nominal_heater(6.3, 0.76)
        # Start from a clearly different reading so a dropped forward
        # (label frozen at 1.0 V) and a correct one (6.3 V) diverge.
        tab.live_panel._update_uh_label(1.0)
        tab.live_panel._update_ih_label(0.10)

        tab.run._on_progress(self._op_ramp_event())

        assert "6.3" in tab.live_panel.lbl_uh.text()
        assert "0.76" in tab.live_panel.lbl_ih.text()

    def test_op_ramp_without_heater_keeps_previous_reading(self):
        """Defence in depth: a heater-less event must not blank the labels."""
        tab = make_health_tab()
        tab.run.goes_on = True  # progress is shown only in a test
        tab.live_panel.set_nominal_heater(6.3, 0.76)
        tab.live_panel._update_uh_label(6.3)
        tab.live_panel._update_ih_label(0.76)

        evt = self._op_ramp_event()
        del evt["uh"]
        del evt["ih"]
        tab.run._on_progress(evt)

        assert "6.3" in tab.live_panel.lbl_uh.text()
        assert "0.76" in tab.live_panel.lbl_ih.text()
        assert "⚠" not in tab.live_panel.lbl_uh.text()

    def test_live_point_event_still_updates_heater(self):
        """Twin path: full measurement points keep driving the labels."""
        tab = make_health_tab()
        tab.run.goes_on = True  # progress is shown only in a test
        tab.live_panel.set_nominal_heater(6.3, 0.76)
        tab.live_panel._update_uh_label(1.0)
        tab.run._on_progress({
            "event": HEALTH_EVENT_LIVE_POINT,
            "point": {"ua": 250.0, "ug1": -7.0, "ug2": 250.0,
                      "uh": 6.3, "ih": 0.76, "ia": 48.0, "ig2": 5.0},
        })
        assert "6.3" in tab.live_panel.lbl_uh.text()


class TestResultCopyButtonInTitleRow:
    """Copy sits in the Result group-box title row - the grid must
    not spend a row on it, and the button must actually land next
    to the title text after a resize."""

    def _box(self):
        import app.health_tab  # noqa: F401  (register widgets)
        from PySide6.QtWidgets import QApplication
        tab = make_health_tab()
        btn = tab.result.copy_btn
        box = btn.parent()
        return tab, box, btn

    def test_button_parent_is_the_result_box(self):
        from app.widget_factory import TitleRowButtonGroupBox
        tab, box, btn = self._box()
        assert isinstance(box, TitleRowButtonGroupBox)
        assert box.title() # the Result box, not some container

    def test_button_not_in_the_grid(self):
        tab, box, btn = self._box()
        assert box.layout().indexOf(btn) == -1

    def test_button_positioned_after_the_title_on_resize(self):
        from app.widget_factory import TITLE_ROW_BUTTON_GAP_PX
        tab, box, btn = self._box()
        # Hidden widgets defer resize delivery, and a child's show() is
        # inert while its parent is hidden — the tab must be shown, same
        # as the first real frame in the application.
        tab.show()
        box.resize(420, 130)
        rect = box.title_label_rect()
        assert btn.x() == rect.right() + TITLE_ROW_BUTTON_GAP_PX
        assert btn.y() >= 0
        assert btn.y() <= rect.bottom()

    def test_click_still_copies_the_result(self):
        from PySide6.QtWidgets import QApplication
        tab, box, btn = self._box()
        tab.result.index.setText("Index: 78%")
        btn.click()
        assert "Index: 78%" in QApplication.clipboard().text()


class TestStatusRowSingleLine:
    """State + progress bar + phase label share one row — three
    stacked rows collapsed into one."""

    def test_all_three_on_one_line(self):
        tab = make_health_tab()
        tab.show()
        ls, pb, pl = tab.run.live_state, tab.run.progress, tab.run.progress_label
        assert ls.y() == pb.y() == pl.y()
        assert ls.x() < pb.x() < pl.x()

    def test_bar_absorbs_the_stretch(self):
        # The bar must be the stretching element: labels keep natural
        # width, otherwise long phase texts squeeze the bar to nothing.
        tab = make_health_tab()
        tab.show()
        assert tab.run.progress.width() > tab.run.live_state.width()
        assert tab.run.progress.width() > tab.run.progress_label.width()
