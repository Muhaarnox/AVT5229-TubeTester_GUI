"""Tests for LivePanel off-nominal heater badge + tooltip.

The badge makes a non-standard heater visible: a stuck-reduced heater (e.g.
80 % after an interrupted emission Uh80 phase) otherwise sits just above the
75 % auto-preheat gate and every subsequent measurement is silently low.
"""

import pytest
from PySide6.QtCore import QRect
from PySide6.QtWidgets import QLabel, QStyle, QStyleOptionGroupBox

from app.live_panel import (
    LivePanel, HEATER_NOMINAL_TOLERANCE_PCT, _PA_OVER, _PA_NORMAL, _PA_WARN,
)
from i18n_setup import t
from lm19.label_formats import WARNING_MARK


class TestAPowerAgainstItsLimit:
    """"Pa: 9.65/14.4 W": nobody was told that the second figure is the 12 W of
    the card and a fifth more."""

    @pytest.mark.parametrize("name, limits, update", [
        ("lbl_pa", "set_pa_limits", "_update_pa_label"), ("lbl_pg2", "set_pg2_limits", "_update_pg2_label")])
    def test_says_what_the_limit_is_made_of(self, qapp, name, limits, update):
        panel = LivePanel()
        getattr(panel, limits)(12.0, 20.0)
        getattr(panel, update)(9.65)
        assert "14.4" in getattr(panel, name).text()
        assert getattr(panel, name).toolTip() == t("live.Power_limit_tooltip", card="12", over="20")
        # ... with none there is nothing to explain
        getattr(panel, limits)(0.0, 20.0)
        getattr(panel, update)(9.65)
        assert getattr(panel, name).toolTip() == ""


class TestTheTitleOfAPanelUnderProtection:

    def _title(self, panel: LivePanel) -> QRect:
        option = QStyleOptionGroupBox()
        panel.initStyleOption(option)
        return panel.style().subControlRect(
            QStyle.ComplexControl.CC_GroupBox, option,
            QStyle.SubControl.SC_GroupBoxLabel, panel)

    @pytest.mark.parametrize("sign", ["show_protection", "_apply_err_border"],
                             ids=["the protection", "an error of the tester"])
    def test_lies_on_no_reading(self, qapp, sign):
        """The red frame took the room of the title away, and it was written
        over "Ua" and "Ug1"."""
        panel = LivePanel(title="Current values")
        panel.resize(700, panel.sizeHint().height())
        getattr(panel, sign)()
        panel.layout().activate()
        title = self._title(panel)
        assert title.height() >= panel.fontMetrics().height()
        readings = [label for label in panel.findChildren(QLabel) if label.text()]
        assert len(readings) > 8
        assert not [label.text() for label in readings if label.geometry().intersects(title)]


class TestPaOverloadAtZeroOverPct:
    """pa_over_pct=0 is an EXACT limit, not 'protection off' — the Pa/Pg2 label
    must still turn red when the dissipation exceeds the max."""

    def test_pa_red_when_over_max_at_zero_over_pct(self, qapp):
        p = LivePanel()
        p.set_pa_limits(pa_max=12.0, pa_over_pct=0)
        p._update_pa_label(13.0)
        # Unfixed: the over_pct>0 clause routes to the else branch (_PA_NORMAL).
        assert p.lbl_pa.styleSheet() == _PA_OVER
        assert "13.00/12 W" in p.lbl_pa.text()  # the limit is shown

    def test_pa_normal_when_under_max_at_zero_over_pct(self, qapp):
        p = LivePanel()
        p.set_pa_limits(pa_max=12.0, pa_over_pct=0)
        p._update_pa_label(5.0)
        assert p.lbl_pa.styleSheet() == _PA_NORMAL

    def test_pg2_red_when_over_max_at_zero_over_pct(self, qapp):
        p = LivePanel()
        p.set_pg2_limits(pg2_max=2.0, pg2_over_pct=0)
        p._update_pg2_label(3.0)
        assert p.lbl_pg2.styleSheet() == _PA_OVER


class TestASmallTubeIsReadInHundredths:
    """The screen of an EF86 is rated at 0.2 W: in tenths 0.245 W over it
    read "0.2/0.2 W" in red."""

    def test_the_screen(self, qapp):
        p = LivePanel()
        p.set_pg2_limits(pg2_max=0.38, pg2_over_pct=20)
        p._update_pg2_label(0.495)
        assert p.lbl_pg2.text().endswith("0.49/0.456 W") or p.lbl_pg2.text().endswith("0.50/0.456 W")
        assert p.lbl_pg2.styleSheet() == _PA_OVER

    def test_a_screen_just_over_its_limit_does_not_read_at_it(self, qapp):
        """0.2 W and the 20 % of a run make 0.24: hundredths alone printed
        "0.24/0.24 W" in red."""
        p = LivePanel()
        p.set_pg2_limits(pg2_max=0.2, pg2_over_pct=20)
        p._update_pg2_label(0.245)
        assert p.lbl_pg2.text().endswith("0.245/0.24 W")
        assert p.lbl_pg2.styleSheet() == _PA_OVER

    def test_the_anode(self, qapp):
        p = LivePanel()
        p.set_pa_limits(pa_max=2.75, pa_over_pct=0)
        p._update_pa_label(2.76)
        assert p.lbl_pa.text().endswith("2.76/2.75 W")
        assert p.lbl_pa.styleSheet() == _PA_OVER
        p._update_pa_label(2.752)
        assert p.lbl_pa.text().endswith("2.752/2.75 W")
        assert p.lbl_pa.styleSheet() == _PA_OVER

    def test_without_a_limit(self, qapp):
        p = LivePanel()
        p._update_pg2_label(0.245)
        assert p.lbl_pg2.text().endswith(" W") and "0.2" in p.lbl_pg2.text()
        assert "/" not in p.lbl_pg2.text().split(" ")[-2]


class TestPaWarnTierAboveZeroOverPct:
    """The gate change must NOT break the WARN (orange) tolerance band at
    over_pct>0: max < pa_w <= limit is orange, above limit is red."""

    def test_warn_tier_between_max_and_limit(self, qapp):
        p = LivePanel()
        p.set_pa_limits(pa_max=12.0, pa_over_pct=10)   # limit = 13.2 W
        p._update_pa_label(13.0)                        # 12 < 13 <= 13.2 → orange
        assert p.lbl_pa.styleSheet() == _PA_WARN
        p._update_pa_label(14.0)                        # > 13.2 → red
        assert p.lbl_pa.styleSheet() == _PA_OVER
        p._update_pa_label(11.0)                        # < 12 → normal
        assert p.lbl_pa.styleSheet() == _PA_NORMAL


class TestTheEdgesOfTheTiers:
    """A reading at the rating is not over it, and one at the limit of
    the run is not past it: both edges are "not more than"."""

    @pytest.mark.parametrize("label", ["pa", "pg2"])
    def test_at_the_rating_with_no_margin(self, qapp, label):
        p = LivePanel()
        getattr(p, f"set_{label}_limits")(12.0, 0)
        getattr(p, f"_update_{label}_label")(12.0)
        assert getattr(p, f"lbl_{label}").styleSheet() == _PA_NORMAL

    @pytest.mark.parametrize("label", ["pa", "pg2"])
    def test_at_the_rating_and_at_the_limit_with_a_margin(self, qapp, label):
        p = LivePanel()
        getattr(p, f"set_{label}_limits")(12.0, 10)
        getattr(p, f"_update_{label}_label")(12.0)
        assert getattr(p, f"lbl_{label}").styleSheet() == _PA_NORMAL
        getattr(p, f"_update_{label}_label")(12.0 * (1.0 + 10 / 100.0))
        assert getattr(p, f"lbl_{label}").styleSheet() == _PA_WARN


class TestHeaterBadge:
    def test_no_nominal_means_no_badge(self, qapp):
        """Without a nominal reference (0), the heater never gets a badge."""
        p = LivePanel()
        p._update_uh_label(5.0)
        assert WARNING_MARK not in p.lbl_uh.text()
        assert p.lbl_uh.toolTip() == ""

    def test_off_nominal_shows_badge_and_tooltip(self, qapp):
        p = LivePanel()
        p.set_nominal_heater(6.3, 0.0)
        p._update_uh_label(5.0)  # 5.0/6.3 ≈ 79 % → 21 % deviation → off-nominal
        assert WARNING_MARK in p.lbl_uh.text()
        assert "79%" in p.lbl_uh.text()
        tip = p.lbl_uh.toolTip()
        assert tip and "6.3" in tip and "5.0" in tip

    def test_within_tolerance_has_no_badge(self, qapp):
        p = LivePanel()
        p.set_nominal_heater(6.3, 0.0)
        p._update_uh_label(6.2)  # ~1.6 % deviation < tolerance
        assert WARNING_MARK not in p.lbl_uh.text()
        assert p.lbl_uh.toolTip() == ""

    def test_above_nominal_also_flags(self, qapp):
        """'Differs from standard' is symmetric — an over-voltage flags too."""
        p = LivePanel()
        p.set_nominal_heater(6.3, 0.0)
        p._update_uh_label(7.2)  # ~114 % → off-nominal
        assert WARNING_MARK in p.lbl_uh.text()
        assert "114%" in p.lbl_uh.text()

    def test_current_heater_badges_on_ih(self, qapp):
        """Current-heated lamp (uh nominal 0, ih nominal > 0): badge is on Ih,
        and the always-~0 Uh never flags (no reference)."""
        p = LivePanel()
        p.set_nominal_heater(0.0, 0.3)
        p._update_ih_label(0.24)  # 80 % → off-nominal
        assert WARNING_MARK in p.lbl_ih.text()
        assert "80%" in p.lbl_ih.text()
        p._update_uh_label(0.0)
        assert WARNING_MARK not in p.lbl_uh.text()

    def test_badge_clears_when_back_to_nominal(self, qapp):
        p = LivePanel()
        p.set_nominal_heater(6.3, 0.0)
        p._update_uh_label(5.0)
        assert WARNING_MARK in p.lbl_uh.text()
        p._update_uh_label(6.3)  # restored
        assert WARNING_MARK not in p.lbl_uh.text()
        assert p.lbl_uh.toolTip() == ""

    def test_tolerance_constant_is_sane(self):
        # A meaningful, small-but-not-trivial tolerance (catches 80 %, ignores
        # verify jitter). Pin so a careless change is noticed.
        assert 1.0 <= HEATER_NOMINAL_TOLERANCE_PCT <= 15.0

    def test_heater_off_pct_helper(self, qapp):
        p = LivePanel()
        assert p._heater_off_pct(5.0, 0.0) is None    # no nominal
        assert p._heater_off_pct(6.3, 6.3) is None    # exactly nominal
        assert p._heater_off_pct(5.0, 6.3) == 79      # off-nominal → clamped int %

    def test_non_finite_reading_does_not_crash(self, qapp):
        """A NaN / inf heater reading must not raise out of the live-update slot
        (round() would). It degrades to no badge rather than crashing — the
        badge is meant to surface anomalies, not blow up the UI callback."""
        p = LivePanel()
        p.set_nominal_heater(6.3, 0.0)
        for bad in (float("nan"), float("inf"), float("-inf")):
            p._update_uh_label(bad)            # must not raise
            assert WARNING_MARK not in p.lbl_uh.text()
            assert p.lbl_uh.toolTip() == ""
            # also via the point path (where a corrupt JSON point could arrive)
            p.update_from_point({"uh": bad, "ih": 0.0, "ua": 0, "ug1": 0,
                                 "ug2": 0, "ia": 0.0, "ig2": 0.0})

    def test_partial_point_keeps_last_heater_reading(self, qapp):
        """A point without uh/ih must not blank the heater labels.

        Partial points arrive during a health test (OP-ramp steps carry no
        heater channel). Defaulting the missing key to 0.0 renders "Uh: 0 V"
        with an off-nominal badge — indistinguishable from a dead heater.
        """
        p = LivePanel()
        p.set_nominal_heater(6.3, 0.76)
        p.update_from_point({"uh": 6.3, "ih": 0.76, "ua": 250, "ug1": -7.0,
                             "ug2": 250, "ia": 48.0, "ig2": 5.0})
        assert "6.3" in p.lbl_uh.text()
        assert WARNING_MARK not in p.lbl_uh.text()

        p.update_from_point({"ua": 250, "ug1": -6.0, "ug2": 250,
                             "ia": 52.0, "ig2": 5.5})  # no uh/ih
        assert "6.3" in p.lbl_uh.text(), "heater voltage was blanked"
        assert "0.76" in p.lbl_ih.text(), "heater current was blanked"
        assert WARNING_MARK not in p.lbl_uh.text()
        assert WARNING_MARK not in p.lbl_ih.text()

    def test_point_with_heater_still_updates_labels(self, qapp):
        """The optional-key guard must not freeze a genuine heater update."""
        p = LivePanel()
        p.set_nominal_heater(6.3, 0.76)
        p.update_from_point({"uh": 6.3, "ih": 0.76, "ua": 0, "ug1": 0,
                             "ug2": 0, "ia": 0.0, "ig2": 0.0})
        p.update_from_point({"uh": 5.0, "ih": 0.60, "ua": 0, "ug1": 0,
                             "ug2": 0, "ia": 0.0, "ig2": 0.0})
        assert "5.0" in p.lbl_uh.text()
        assert WARNING_MARK in p.lbl_uh.text()   # off-nominal badge follows
        assert "0.6" in p.lbl_ih.text()
        assert WARNING_MARK in p.lbl_ih.text()
        # An explicit zero IS a reading — a real heater-off must show through.
        p.update_from_point({"uh": 0.0, "ih": 0.0, "ua": 0, "ug1": 0,
                             "ug2": 0, "ia": 0.0, "ig2": 0.0})
        assert "0.0" in p.lbl_uh.text()

    def test_negative_reading_shows_zero_percent_not_negative(self, qapp):
        """A glitch negative reading flags as off-nominal but displays '0 %',
        not a confusing negative percentage."""
        p = LivePanel()
        p.set_nominal_heater(6.3, 0.0)
        p._update_uh_label(-0.5)
        assert WARNING_MARK in p.lbl_uh.text()
        assert "0%" in p.lbl_uh.text()
        assert "-" not in p.lbl_uh.text().split("(")[-1]  # no negative in the badge


class TestLiveIaUsesTheRangeFlag:
    """``update_values`` takes raw poller data: the Ia reading is calibrated
    with the slot named by ``data["ia_range"]`` (firmware ``?Rg;``), never by
    a value threshold — 16 mA is legal on both ranges."""

    @staticmethod
    def _data(ia_range):
        return {"ua": 100, "ug1": 200, "ug2": 0, "uh": 63, "ih": 30,
                "ia": 1600, "ia_range": ia_range, "ig2": 0, "an": 1, "er": 0}

    @staticmethod
    def _cal():
        from lm19.calibration import CalibrationData
        cal = CalibrationData()
        cal.set_channel("ia_low", "read", 2.0, 0.0)
        cal.set_channel("ia_high", "read", 3.0, 0.0)
        return cal

    @pytest.mark.parametrize("flag,shown", [(0, "32.00"), (1, "48.00")])
    def test_label_and_pa_follow_the_flag(self, qapp, flag, shown):
        p = LivePanel()
        pa_w = p.update_values(self._data(flag), self._cal())
        assert shown in p.lbl_ia.text()
        assert pa_w == pytest.approx(100.0 * float(shown) / 1000.0)

    def test_missing_flag_is_a_programming_error(self, qapp):
        p = LivePanel()
        data = self._data(0)
        del data["ia_range"]
        with pytest.raises(KeyError):
            p.update_values(data, self._cal())
