"""Tests for lm19.calibration module."""

import itertools
import json
import os
import random
from pathlib import Path

import pytest

from lm19.calibration import (
    CAL_MIN_FIT_SPAN_MA,
    CAL_POINT_BOUNDS_MA,
    CAL_RESISTOR_ONE_FOR_ALL_OHM,
    CAL_RESISTOR_ONE_FOR_ALL_W,
    CAL_STITCH_ABOVE_MA,
    CAL_STITCH_MA,
    CAL_STITCH_START_MA,
    CAL_STITCH_STEP_V,
    stitch_voltages,
    stitched_high_offset,
    CAL_RESISTOR_POWER_FRACTION,
    CAL_RESISTOR_RECOMMENDED_OHM,
    calibration_points,
    recommended_power_w,
    CalibrationData,
    ChannelCal,
    IA_RANGE_CHANNEL,
    IA_RANGE_CHANNELS,
    SET_LIMITS,
)
from lm19.calibration import (
    CAL_LARGE_CORRECTION,
    STILL_JUDGED_BY,
    correction_share,
    resistor_too_small,
    resting,
)
from lm19.constants import IA_RANGE_20MA, IA_RANGE_200MA, IA_RANGES


class TestChannelCal:
    def test_default_is_transparent(self):
        cc = ChannelCal()
        assert cc.apply(100.0) == pytest.approx(100.0)
        assert cc.is_default()

    def test_gain_only(self):
        cc = ChannelCal(gain=1.05)
        assert cc.apply(100.0) == pytest.approx(105.0)
        assert not cc.is_default()

    def test_offset_only(self):
        cc = ChannelCal(offset=-2.5)
        assert cc.apply(100.0) == pytest.approx(97.5)

    def test_gain_and_offset(self):
        cc = ChannelCal(gain=0.98, offset=1.5)
        assert cc.apply(200.0) == pytest.approx(200.0 * 0.98 + 1.5)

    def test_quality_field(self):
        cc = ChannelCal(gain=1.01, quality={"point_spread": 10.0})
        assert cc.quality["point_spread"] == 10.0
        assert not cc.is_default()

    def test_quality_default_none(self):
        cc = ChannelCal()
        assert cc.quality is None


class TestCalibrationData:
    def test_default_transparent(self):
        cal = CalibrationData()
        assert cal.apply_read("ua", 200.0) == pytest.approx(200.0)
        assert cal.apply_set("ua", 200.0) == pytest.approx(200.0)

    def test_apply_read_with_correction(self):
        cal = CalibrationData()
        cal.set_channel("ua", "read", 1.02, -3.0)
        assert cal.apply_read("ua", 200.0) == pytest.approx(200.0 * 1.02 - 3.0)

    def test_apply_set_with_clamping(self):
        cal = CalibrationData()
        cal.set_channel("ua", "set", 1.0, 350.0)
        result = cal.apply_set("ua", 200.0)
        assert result == pytest.approx(300.0)

    def test_apply_set_negative_clamp(self):
        cal = CalibrationData()
        cal.set_channel("ua", "set", 1.0, -250.0)
        result = cal.apply_set("ua", 50.0)
        assert result == pytest.approx(0.0)

    def test_reset_channel(self):
        cal = CalibrationData()
        cal.set_channel("ua", "read", 1.05, -2.0)
        assert not cal.get_channel("ua", "read").is_default()
        cal.reset_channel("ua", "read")
        assert cal.get_channel("ua", "read").is_default()

    def test_reset_all(self):
        cal = CalibrationData()
        cal.set_channel("ua", "read", 1.05, -2.0)
        cal.set_channel("ia_low", "read", 0.99, -0.08)
        assert cal.calibrated_channels_count() == 2
        cal.reset_all()
        assert cal.calibrated_channels_count() == 0

    def test_dirty_flag(self):
        cal = CalibrationData()
        assert not cal.dirty
        cal.set_channel("ua", "read", 1.0, 0.1)
        assert cal.dirty

    def test_snapshot_restore(self):
        cal = CalibrationData()
        cal.set_channel("ua", "read", 1.05, -2.0)
        snap = cal.snapshot()
        cal.set_channel("ua", "read", 1.10, -5.0)
        assert cal.get_channel("ua", "read").gain == pytest.approx(1.10)
        cal.restore(snap)
        assert cal.get_channel("ua", "read").gain == pytest.approx(1.05)

    def test_snapshot_includes_meter_accuracy(self):
        cal = CalibrationData()
        cal.meter_accuracy_pct["ua"] = 0.3
        snap = cal.snapshot()
        cal.meter_accuracy_pct["ua"] = 2.0
        cal.restore(snap)
        assert cal.meter_accuracy_pct["ua"] == pytest.approx(0.3)


class TestIaRangeSplit:
    """Ia has two hardware ranges with separate fits; the firmware range
    flag of the reading (``?Rg;``) selects the slot, never the value."""

    def test_default_channels_have_ia_low_and_high(self):
        cal = CalibrationData()
        assert "ia_low_read" in cal.channels
        assert "ia_high_read" in cal.channels
        assert "ia_read" not in cal.channels

    def test_range_flag_map_covers_every_flag_and_slot(self):
        assert set(IA_RANGE_CHANNEL) == set(IA_RANGES)
        assert set(IA_RANGE_CHANNEL.values()) == set(IA_RANGE_CHANNELS)
        assert IA_RANGE_CHANNEL[IA_RANGE_20MA] == "ia_low"
        assert IA_RANGE_CHANNEL[IA_RANGE_200MA] == "ia_high"

    def test_apply_read_selects_low_range_by_flag(self):
        cal = CalibrationData()
        cal.set_channel("ia_low", "read", 1.05, -0.1)
        cal.set_channel("ia_high", "read", 0.98, 0.5)
        result = cal.apply_read("ia", 10.0, ia_range=IA_RANGE_20MA)
        assert result == pytest.approx(10.0 * 1.05 - 0.1)

    def test_apply_read_selects_high_range_by_flag(self):
        cal = CalibrationData()
        cal.set_channel("ia_low", "read", 1.05, -0.1)
        cal.set_channel("ia_high", "read", 0.98, 0.5)
        result = cal.apply_read("ia", 50.0, ia_range=IA_RANGE_200MA)
        assert result == pytest.approx(50.0 * 0.98 + 0.5)

    def test_flag_wins_over_value_inside_the_hysteresis_band(self):
        """16 mA can come from either range (switch up ~16.5, down ~14.7 mA):
        the same value is corrected by the slot the flag names."""
        cal = CalibrationData()
        cal.set_channel("ia_low", "read", 2.0, 0.0)
        cal.set_channel("ia_high", "read", 3.0, 0.0)
        assert cal.apply_read("ia", 16.0, ia_range=IA_RANGE_20MA) == pytest.approx(32.0)
        assert cal.apply_read("ia", 16.0, ia_range=IA_RANGE_200MA) == pytest.approx(48.0)
        # ...and a value far outside the band still follows the flag
        assert cal.apply_read("ia", 100.0, ia_range=IA_RANGE_20MA) == pytest.approx(200.0)
        assert cal.apply_read("ia", 2.0, ia_range=IA_RANGE_200MA) == pytest.approx(6.0)

    def test_ia_without_flag_is_a_programming_error(self):
        cal = CalibrationData()
        with pytest.raises(TypeError):
            cal.apply_read("ia", 10.0)

    def test_unknown_flag_is_a_data_error(self):
        cal = CalibrationData()
        with pytest.raises(ValueError):
            cal.apply_read("ia", 10.0, ia_range=2)

    def test_flag_on_other_channel_is_a_programming_error(self):
        cal = CalibrationData()
        with pytest.raises(TypeError):
            cal.apply_read("ig2", 10.0, ia_range=IA_RANGE_20MA)

    def test_default_ia_transparent(self):
        cal = CalibrationData()
        assert cal.apply_read("ia", 5.0, ia_range=IA_RANGE_20MA) == pytest.approx(5.0)
        assert cal.apply_read("ia", 100.0, ia_range=IA_RANGE_200MA) == pytest.approx(100.0)


class TestCalibrationPoints:
    """The two points of a current channel follow the load resistor and its
    rating: source window, range bounds, power fraction, fit span."""

    @pytest.mark.parametrize("channel", CAL_POINT_BOUNDS_MA)
    def test_points_inside_the_window_are_the_channel_bounds(self, channel):
        """A resistor in the recommended window reaches the floor at the low
        point; the high point is the cap or the limit of the source."""
        floor, _cap = CAL_POINT_BOUNDS_MA[channel]
        smallest, largest = (calibration_points(channel, r)
                             for r in CAL_RESISTOR_RECOMMENDED_OHM[channel])
        for points in (smallest, largest):
            assert points.low_ma == pytest.approx(floor)
            assert points.usable
        assert not largest.power_limited

    def test_low_point_rises_with_a_small_resistor(self):
        # 2 kOhm: 30 V already drives 15 mA — above the 5 mA floor
        pts = calibration_points("ia_low", 2_000.0)
        assert pts.low_ma == pytest.approx(15.0)
        assert pts.high_ma == pytest.approx(13.0)
        assert not pts.usable
        # 2 kOhm is right for the 200 mA range: 20 mA at 40 V, 145 mA at 290 V
        pts = calibration_points("ia_high", 2_000.0)
        assert pts.low_ma == pytest.approx(20.0)
        assert pts.high_ma == pytest.approx(145.0)
        assert pts.usable

    def test_high_point_falls_with_a_large_resistor(self):
        pts = calibration_points("ia_low", 29_000.0)      # 10.0 mA at 290 V
        assert pts.high_ma == pytest.approx(10.0)
        assert pts.span_ma == pytest.approx(CAL_MIN_FIT_SPAN_MA)
        assert pts.usable  # boundary: equality is usable
        assert not calibration_points("ia_low", 30_000.0).usable
        pts = calibration_points("ia_high", 11_600.0)     # 25.0 mA at 290 V
        assert pts.span_ma == pytest.approx(CAL_MIN_FIT_SPAN_MA, abs=5e-7)
        assert pts.usable
        assert not calibration_points("ia_high", 12_000.0).usable

    def test_span_boundary_from_below_with_a_small_resistor(self):
        pts = calibration_points("ia_low", 3_750.0)       # 8.0 mA at 30 V
        assert pts.span_ma == pytest.approx(CAL_MIN_FIT_SPAN_MA)
        assert pts.usable
        assert not calibration_points("ia_low", 3_700.0).usable

    def test_rating_cuts_the_high_point_back_and_says_so(self):
        full = calibration_points("ia_high", 9_840.0)                 # 29.47 mA from the source
        assert not full.power_limited
        limited = calibration_points("ia_high", 9_840.0, 10.0)        # sqrt(5 W / 9840) = 22.5 mA
        assert limited.power_limited
        assert limited.high_ma == pytest.approx((0.5 * 10.0 / 9_840.0) ** 0.5 * 1000.0)
        assert limited.high_unlimited_ma == pytest.approx(full.high_ma)
        assert limited.power_w(9_840.0) == pytest.approx(5.0)
        assert not limited.usable
        # a rating that allows more than the source does changes nothing
        generous = calibration_points("ia_high", 9_840.0, 50.0)
        assert not generous.power_limited
        assert generous.high_ma == pytest.approx(full.high_ma)
        # unknown rating (None / 0): the source alone limits
        for w in (None, 0.0):
            assert calibration_points("ia_high", 9_840.0, w) == full

    def test_rating_limit_respects_the_cap_as_well(self):
        pts = calibration_points("ia_high", 2_000.0, 50.0)   # 111.8 mA by the rating, 145 by the source
        assert pts.power_limited
        assert pts.high_ma == pytest.approx((25.0 / 2_000.0) ** 0.5 * 1000.0)
        assert pts.high_unlimited_ma == pytest.approx(145.0)

    @pytest.mark.parametrize("channel, r", [
        ("ia_high", 9_840.0), ("ia_high", 2_000.0), ("ia_low", 10_000.0), ("ig2", 10_000.0)])
    def test_recommended_power_lets_the_full_high_point_through(self, channel, r):
        w = recommended_power_w(channel, r)
        assert not calibration_points(channel, r, w).power_limited
        assert calibration_points(channel, r, w * 0.9).power_limited

    def test_recommended_power_in_numbers(self):
        # 29 mA: what 290 V drive through it
        assert recommended_power_w("ia_high", 10_000.0) == pytest.approx(
            0.029 ** 2 * 10_000.0 / CAL_RESISTOR_POWER_FRACTION)

    def test_one_resistor_for_all_channels_is_inside_every_window_and_usable(self):
        r_min, r_max = CAL_RESISTOR_ONE_FOR_ALL_OHM
        for channel, (lo, hi) in CAL_RESISTOR_RECOMMENDED_OHM.items():
            assert r_min >= lo, channel
            assert r_max <= hi, channel
            for r in (r_min, r_max):
                pts = calibration_points(channel, r, CAL_RESISTOR_ONE_FOR_ALL_W)
                assert pts.usable, (channel, r)
                assert not pts.power_limited, (channel, r)  # the rating keeps the full top point
        # one step less of rating and the hottest case is cut back
        assert calibration_points("ia_high", r_min, CAL_RESISTOR_ONE_FOR_ALL_W * 0.9).power_limited

    def test_volts_and_power_of_the_points(self):
        pts = calibration_points("ia_low", 9_840.0)
        assert pts.volts(9_840.0) == (49.0, 128.0)
        assert pts.power_w(9_840.0) == pytest.approx(0.013 ** 2 * 9_840.0)

    def test_volts_of_an_unusable_pair_stay_inside_the_source_window(self):
        # 1 MOhm: the 5 mA floor would need 5000 V; 10 Ohm: the 13 mA cap 0.13 V
        assert calibration_points("ia_low", 1_000_000.0).volts(1_000_000.0) == (290.0, 290.0)
        assert calibration_points("ia_low", 10.0).volts(10.0) == (30.0, 30.0)

    def test_a_resistor_that_draws_too_much_at_the_least_voltage_is_too_small(self):
        # 30 V give 13.04 mA and 12.99 mA, and the 20 mA range is
        # calibrated up to 13: the second is merely unusable
        assert resistor_too_small("ia_low", 2_300.0)
        assert not resistor_too_small("ia_low", 2_310.0)
        assert not calibration_points("ia_low", 2_310.0).usable
        # (the cap is the channel's own: 20 and 150 mA)
        assert resistor_too_small("ig2", 1_499.0)
        assert not resistor_too_small("ig2", 1_501.0)
        assert resistor_too_small("ia_high", 199.0)
        assert not resistor_too_small("ia_high", 201.0)
        # one that is far too big has its points the wrong way round as well
        big = calibration_points("ia_low", 10_000_000.0)
        assert big.high_ma < big.low_ma
        assert not resistor_too_small("ia_low", 10_000_000.0)

    def test_rejects_unknown_channel_and_bad_resistor(self):
        with pytest.raises(ValueError):
            calibration_points("ua", 10_000.0)
        with pytest.raises(ValueError):
            calibration_points("ia_low", 0.0)


class TestAnOutputAtRest:
    """When a reading may be averaged: an output is on its way for seconds;
    and which of the readings. The first three runs are what the tester gave
    on the bench, a reading every 0.22 s from the command on."""

    #: the grid let go from its lock, to -2 V
    GRID = (-24.06, -22.65, -19.93, -18.28, -16.73, -14.59, -13.29, -11.5,
            -10.42, -9.41, -8.47, -7.18, -6.41, -5.34, -4.7, -4.1, -3.31,
            -2.83, -2.2, -2.06, -2.06, -2.06, -2.05, -2.06, -2.06, -2.05,
            -2.06, -2.06, -2.05, -2.06)
    #: a resistor's current with the anode on its way to 49 V
    CURRENT = (18.3, 15.3, 5.03, 5.05, 5.09, 5.07, 5.07, 5.08, 5.07, 5.07,
               5.14, 5.08, 5.08, 5.1, 5.08, 5.08, 5.07)
    #: no current, and the bursts of the grid pump in the leads
    BURSTS = (0.03, 0.06, 0.55, 0.06, 0.44, 0.25, 0.33, 0.36, 0.33, 0.64,
              0.21, 0.53, 0.43, 0.22, 0.27, 0.05, 0.22, 0.06, 0.33, 0.17,
              0.41, 0.1, 0.11, 0.04, 0.17, 0.18, 0.05, 0.27, 0.33, 0.38)
    STEP = 0.01

    def _means(self, readings, n=STILL_JUDGED_BY, step=STEP):
        """What would be taken of each run of *n* in turn; None: not yet."""
        means = []
        for at in range(len(readings) - n + 1):
            run = readings[at:at + n]
            places = resting(run, step)
            means.append(sum(run[place] for place in places) / len(places)
                         if places else None)
        return means

    def test_a_grid_is_waited_for_until_it_has_arrived(self):
        means = self._means(self.GRID)
        # (with the last two readings of the way in the run, and without them
        # in the mean)
        assert [mean is None for mean in means] == [True] * 17 + [False] * 4
        for mean in means[17:]:
            assert mean == pytest.approx(-2.06, abs=0.005)

    def test_a_current_is_taken_once_the_anode_stands(self):
        for n in (STILL_JUDGED_BY, 14):
            means = self._means(self.CURRENT, n)
            # (two steps between its halves pass for a movement)
            assert None not in means[2:]
            for mean in means:
                if mean is not None:
                    assert mean == pytest.approx(5.075, abs=0.015)

    #: a run taken for a movement costs a reading more: so many of them in a
    #: row at the most on the bursts of the bench (which grow smaller), and
    #: so many on average for white noise
    MORE_READINGS, MORE_ON_AVERAGE = 5, 0.5

    def test_a_noisy_one_that_goes_nowhere_is_not_waited_for(self):
        for n in (STILL_JUDGED_BY, 20):
            runs = [resting(self.BURSTS[at:at + n], self.STEP)
                    for at in range(len(self.BURSTS) - n + 1)]
            for at in range(len(runs) - self.MORE_READINGS):
                assert list(range(n)) in runs[at:at + self.MORE_READINGS + 1], (n, at)

    def test_noise_alone_stands_still(self):
        chance = random.Random(1)
        for n in (STILL_JUDGED_BY, 20, 50):
            more = []
            for _ in range(500):
                run = [chance.gauss(20.0, 0.05) for _ in range(n)]
                while not resting(run[-n:], self.STEP):
                    run.append(chance.gauss(20.0, 0.05))
                more.append(len(run) - n)
            assert sum(more) / len(more) < self.MORE_ON_AVERAGE, n

    def test_noise_is_not_thinned(self):
        """(Without its far readings a noisy run would look quieter than it
        is.)"""
        chance = random.Random(3)
        for n, share in ((STILL_JUDGED_BY, 0.98), (20, 0.998), (50, 0.9995)):
            runs = [resting([chance.gauss(20.0, 0.05) for _ in range(n)],
                            self.STEP) for _ in range(400)]
            kept = [len(places) / n for places in runs if places]
            assert sum(kept) / len(kept) > share, n

    def test_a_slow_ramp_never_does(self):
        """A heater goes 0.06 V in a frame of 0.1 s and is read to 0.1 V:
        twice in a frame, every frame, every second one."""
        for pace in (0.06, 0.132):
            ramp = [round(3.0 + pace * k, 1) for k in range(120)]
            for n in (STILL_JUDGED_BY, 20, 50):
                for way in (ramp, [-v for v in ramp]):
                    assert set(self._means(way, n, step=0.1)) == {None}, (pace, n)

    def test_one_step_of_the_reading_is_no_movement(self):
        """(An anode is read in whole volts.)"""
        run = [50.0] * 5 + [51.0] * 5
        assert resting(run, 1.0)
        assert not resting(run, 0.99)
        assert not resting([50.0] * 5 + [52.0] * 5, 1.0)

    def test_the_last_piece_of_the_way_does_not_hide_in_the_mean(self):
        """(Two steps are what noise of half a step makes now and then.)"""
        for at in (0, 4, 9):
            for value, kept in ((45.0, False), (47.0, False), (48.0, True),
                                (52.0, True), (53.0, False)):
                run = [50.0] * 10
                run[at] = value
                assert (at in resting(run, 1.0)) is kept, (at, value)

    def test_a_step_is_a_step_in_floats_too(self):
        """(3.2 - 3.0 is 0.2000000000000002.)"""
        for step in (0.1, 0.01):
            for middle in range(1, 160):
                run = [middle * step] * 10
                run[4], run[7] = (middle + 2) * step, (middle - 2) * step
                assert resting(run, step) == list(range(10)), middle
                half = [middle * step] * 5 + [(middle + 1) * step] * 5
                assert resting(half, step), middle

    def test_one_wild_reading_is_left_out_wherever_it_stands(self):
        """A digit lost on the way makes 50 of 250, and an answer has no
        checksum. Whoever waited for a run without one waited in vain: with
        the leads on, one reading in ten was off on the bench. (At the end
        it costs a reading more: nobody knows yet that it is one.)"""
        for n in (STILL_JUDGED_BY, STILL_JUDGED_BY + 1, 20, 51):
            for flicker in (0, 1):
                run = [250.0 + flicker * (at % 2) for at in range(n)]
                everywhere = list(range(n))
                assert resting(run, 1.0) == everywhere
                for at in range(n):
                    for wild in (0.0, 20.0, 50.0, 25.0, 235.0, 265.0, 2500.0):
                        spoiled = run[:at] + [wild] + run[at + 1:]
                        assert resting(spoiled, 1.0) == (
                            (everywhere[:at] + everywhere[at + 1:] if at < n - 1 else [])), (
                            (n, flicker, at, wild))

    def test_another_level_at_the_end_is_waited_for(self):
        """The readings of an output that has gone from 250 V to 238 in the
        last fifth of the run are no wild ones: the mean would be of the
        level it has left, and the meter shows the new one."""
        for n in (STILL_JUDGED_BY, 20, 50):
            for level in (238.0, 262.0, 0.0):
                both = [250.0] * n + [level] * n
                whose = [set(run[at] for at in resting(run, 1.0))
                         for run in (both[at:at + n] for at in range(n + 1))]
                there = n - n // 5          # readings of it that will do
                assert whose == [{250.0}] + [set()] * (there - 1) + [{level}] * (n - there + 1), (
                    (n, level))

    def test_so_is_one_among_noisy_ones(self):
        chance = random.Random(2)
        for wild in (0.05, 0.5, 4.0, 6.0, 50.0):
            for at in range(STILL_JUDGED_BY):
                run = [chance.gauss(5.0, 0.02) for _ in range(STILL_JUDGED_BY)]
                run[at] = wild
                kept = resting(run, self.STEP)
                assert at not in kept, (wild, at)
                if at == STILL_JUDGED_BY - 1:
                    assert kept == [], wild

    def test_a_fifth_of_them_may_be_wild_and_no_more(self):
        """Three of ten did not pass for noise either, wherever they stood:
        a spoiled line is told of, not averaged."""
        for n, most in ((10, 2), (11, 2), (50, 10)):
            for count in (most, most + 1):
                run = [250.0] * n
                for at in range(count):
                    run[3 * at] = 50.0
                kept = resting(run, 1.0)
                assert len(kept) == (n - count if count == most else 0)
                assert {run[at] for at in kept} == ({250.0} if count == most else set())
        for places in itertools.combinations(range(10), 3):
            for wild in (0.0, 50.0, 750.0):
                run = [250.0 + at % 2 for at in range(10)]
                for place in places:
                    run[place] = wild
                assert resting(run, 1.0) == [], (places, wild)

    def test_the_jump_of_an_output_does_not_pass_for_noise(self):
        assert resting([0.0, 0.0, 0.0] + [50.0] * 7, 1.0) == []
        assert resting([0.0] * 5 + [50.0] * 5, 1.0) == []
        assert resting([0.0, 0.0] + [50.0] * 8, 1.0) == list(range(2, 10))

    def test_a_wild_one_does_not_make_up_for_a_movement(self):
        """Wherever it stands in a run of an output on its way, and whatever
        it is. (In the mean of a half it did: a heater at 8.9 V passed for
        one at rest at 12, and the mean was shown without a mark.)"""
        heater = tuple(round(3.0 + 0.132 * at, 1) for at in range(70))
        amperes = tuple(round(0.5 + 0.019 * at, 2) for at in range(80))
        fall = tuple(round(-1.92 - 20.2 * 0.46 ** at, 2) for at in range(12))
        tried = 0
        for way, step, on_its_way in ((self.GRID, 0.01, 17), (heater, 0.1, 61),
                                      (amperes, 0.01, 71), (fall, 0.01, 3)):
            for start in range(on_its_way):
                run = way[start:start + STILL_JUDGED_BY]
                for at, share in itertools.product(
                        range(STILL_JUDGED_BY), (0.0, 0.1, 0.5, 2.0, 10.0)):
                    spoiled = list(run)
                    spoiled[at] = round(run[at] * share / step) * step
                    assert resting(spoiled, step) == [], (start, at, spoiled)
                    tried += 1
        assert tried > 7000

    def test_the_end_of_the_way_does_not_hide_among_the_kept(self):
        """(A heater nearly there, and a reading or two spoiled after it: the
        mean was 11.7 V for 11.9.)"""
        for run in ((11.1, 11.4, 11.6, 11.8, 11.8, 11.9, 11.9, 1.9, 11.9, 11.9),
                    (11.3, 11.6, 51.8, 11.9, 12.0, 12.0, 12.1, 12.1, 1.1, 12.1),
                    (2.7, 2.8, 2.9, 2.9, 2.9, 3.0, 3.0, 3.0, 3.0, 3.0)):
            for way in (run, [-reading for reading in run]):
                assert resting(way, 0.1) == [], way
        # ... nor does a wild one hide in the width of the way itself
        assert resting((4.4, 4.3, 4.5, 4.7, 5.0, 4.9, 0.5, 5.3, 5.5, 5.4), 0.1) == []
        # ... and is taken once it is there
        assert resting((11.8, 11.8, 11.9, 11.9, 1.9, 11.9, 11.9, 11.9, 11.9, 11.9), 0.1) == (
            [0, 1, 2, 3, 5, 6, 7, 8, 9])

    def test_nor_do_two_of_them_often(self):
        """(One in thirty spoiled on a bad line, two in a run of ten: one run
        of a few thousand.)"""
        passed = tried = 0
        for start in range(17):
            run = self.GRID[start:start + STILL_JUDGED_BY]
            for places in itertools.combinations(range(STILL_JUDGED_BY), 2):
                for share in (0.0, 0.1, 0.5, 2.0, 10.0):
                    spoiled = [reading * share if at in places else reading
                               for at, reading in enumerate(run)]
                    tried += 1
                    passed += bool(resting(spoiled, self.STEP))
        assert passed / tried < 0.01

    def test_the_wild_ones_do_not_hide_a_movement(self):
        ramp = [100.0 + at for at in range(20)]
        ramp[3], ramp[15] = 900.0, 0.0
        assert resting(ramp, 1.0) == []
        steady = [100.0] * 20
        steady[0], steady[1] = 900.0, 900.0
        assert resting(steady, 1.0) == list(range(2, 20))

    def test_a_load_that_warms_up_is_not_waited_for(self):
        """(It would warm on; a tenth of a per cent is well under what a
        meter is good for.)"""
        assert resting([100.0] * 5 + [100.1] * 5, self.STEP)
        assert not resting([100.0] * 5 + [100.2] * 5, self.STEP)


class TestHowLargeACorrectionIs:
    """It is judged at the values it was made at: 1.2 typed for the -2 V of
    a grid is an offset that the slope does not show."""

    def test_by_what_share_it_moves_a_value(self):
        assert correction_share(0.9, 0.0, 10.0, 0.01) == pytest.approx(1.0 / 9.0)
        assert correction_share(1.25, 0.0, 10.0, 0.01) == pytest.approx(0.2)
        assert correction_share(1.0, 1.0, 4.0, 0.01) == pytest.approx(0.2)
        # a grid of -2 V called -1.2, with -20 right
        gain, offset = CalibrationData.compute_two_point(-1.2, -20.0, -2.0, -20.0)
        assert abs(gain - 1.0) < 0.05
        assert correction_share(gain, offset, -2.0, 0.01) == pytest.approx(0.8 / 1.2)
        assert correction_share(gain, offset, -20.0, 0.01) == pytest.approx(0.0)

    def test_two_steps_of_the_reading_are_none(self):
        """(A heater is read to 0.1 V, and 0.2 of 3 V are no fault.)"""
        assert correction_share(1.0, 0.2, 3.0, 0.1) == 0.0
        assert correction_share(1.0, -0.2, 3.0, 0.1) == 0.0
        assert correction_share(1.0, 0.3, 3.0, 0.1) == pytest.approx(0.3 / 3.3)

    def test_one_to_nothing_is_no_share(self):
        assert correction_share(1.0, -50.0, 50.0, 1.0) == 0.0

    def test_the_next_resistor_of_a_row_is_large_and_the_bench_is_not(self):
        """What the tester on the bench needed at its two points, by the
        records; and every neighbour of the E24 row for the one connected."""
        for read, true in ((5.011, 4.98), (12.98, 12.907), (20.633, 20.02),
                           (30.544, 29.472), (22.98, 21.85), (9.856, 9.834),
                           (19.56, 19.818)):
            assert correction_share(true / read, 0.0, read, 0.01) < CAL_LARGE_CORRECTION, (
                (read, true))
        row = (10, 11, 12, 13, 15, 16, 18, 20, 22, 24, 27, 30, 33, 36, 39, 43,
               47, 51, 56, 62, 68, 75, 82, 91, 100)
        for one, other in zip(row, row[1:]):
            for gain in (one / other, other / one):
                assert correction_share(gain, 0.0, 10.0, 0.01) > CAL_LARGE_CORRECTION, (one, other)


class TestRangeStitch:
    """The stitch current sits inside the band on both ranges, the approach
    comes from below in steps the frame mean cannot mistake, and the 200 mA
    offset makes the two calibrated readings equal."""

    def test_stitch_current_is_inside_the_band_with_margin(self):
        from tests._fake_device import FAKE_IA_RANGE_DOWN_MA, FAKE_IA_RANGE_UP_MA
        assert CAL_STITCH_MA > FAKE_IA_RANGE_DOWN_MA + 0.5
        assert CAL_STITCH_MA < FAKE_IA_RANGE_UP_MA - 0.5
        assert CAL_STITCH_START_MA < FAKE_IA_RANGE_DOWN_MA  # the 20 mA range is certain there
        assert CAL_STITCH_ABOVE_MA > FAKE_IA_RANGE_UP_MA  # the 200 mA range is certain there

    @pytest.mark.parametrize("r", [9_840.0, 6_800.0, 2_000.0, 10_000.0])
    def test_both_ways_go_by_small_steps_and_end_at_the_stitch_voltage(self, r):
        from_below, v_stitch, from_above = stitch_voltages(r)
        assert v_stitch == round(CAL_STITCH_MA * r / 1000.0)
        assert from_below[-1] == from_above[-1] == v_stitch
        assert from_below[0] == round(CAL_STITCH_START_MA * r / 1000.0)
        assert from_above[0] == round(CAL_STITCH_ABOVE_MA * r / 1000.0)
        assert all(0 < b - a <= CAL_STITCH_STEP_V for a, b in zip(from_below, from_below[1:]))
        assert all(0 < a - b <= CAL_STITCH_STEP_V for a, b in zip(from_above, from_above[1:]))

    def test_the_stitch_voltages_in_numbers(self):
        assert stitch_voltages(9_840.0) == (
            [128, 133, 138, 143, 148, 152], 152, [197, 192, 187, 182, 177, 172, 167, 162, 157, 152])
        with pytest.raises(ValueError):
            stitch_voltages(0.0)

    def test_stitched_offset_makes_both_ranges_agree_at_the_seam(self):
        cal = CalibrationData()
        cal.set_channel("ia_low", "read", 1.02, -0.10)      # the 20 mA range's own fit
        dev_low, dev_high, gain_high = 16.45, 17.37, 0.988
        offset = stitched_high_offset(cal, dev_low, dev_high, gain_high)
        on_low = cal.apply_read("ia", dev_low, ia_range=IA_RANGE_20MA)
        assert gain_high * dev_high + offset == pytest.approx(on_low, abs=5e-10)
        # a two-point offset of the 200 mA range would not: it knows nothing of the 20 mA fit
        assert gain_high * dev_high + 0.0 != pytest.approx(on_low, abs=0.05)
        # identity 20 mA fit: the raw 20 mA reading is the anchor
        assert stitched_high_offset(CalibrationData(), 16.45, 17.37, 1.0) == pytest.approx(-0.92)


class TestMeterAccuracy:
    def test_default_values(self):
        cal = CalibrationData()
        assert cal.meter_accuracy_pct["ua"] == pytest.approx(0.5)
        assert cal.meter_accuracy_pct["ia_low"] == pytest.approx(1.0)


class TestTwoPointCalibration:
    def test_identity(self):
        gain, offset = CalibrationData.compute_two_point(50.0, 250.0, 50.0, 250.0)
        assert gain == pytest.approx(1.0)
        assert offset == pytest.approx(0.0)

    def test_gain_error(self):
        gain, offset = CalibrationData.compute_two_point(48.7, 251.3, 51.0, 249.0)
        assert gain == pytest.approx((251.3 - 48.7) / (249.0 - 51.0))
        expected_offset = 48.7 - 51.0 * gain
        assert offset == pytest.approx(expected_offset)

    def test_roundtrip(self):
        gain, offset = CalibrationData.compute_two_point(48.7, 251.3, 51.0, 249.0)
        assert 51.0 * gain + offset == pytest.approx(48.7, abs=5e-6)
        assert 249.0 * gain + offset == pytest.approx(251.3, abs=5e-6)

    def test_identical_readings_raises(self):
        with pytest.raises(ValueError):
            CalibrationData.compute_two_point(100, 200, 150, 150)


class TestCurrentTwoPoint:
    def test_reference_current_is_voltage_over_resistor_in_ma(self):
        # 9.84 kOhm bench resistor at 150 V → 15.244 mA
        assert CalibrationData.reference_current_ma(9840.0, 150.0) == (
            pytest.approx(15.2439, abs=5e-5))
        assert CalibrationData.reference_current_ma(2000.0, 0.0) == pytest.approx(0.0)

    def test_reference_current_rejects_non_positive_resistor(self):
        with pytest.raises(ValueError):
            CalibrationData.reference_current_ma(0.0, 100.0)
        with pytest.raises(ValueError):
            CalibrationData.reference_current_ma(-10.0, 100.0)


class TestSetTwoPoint:
    def test_identity(self):
        gain, offset = CalibrationData.compute_set_two_point(50, 50, 250, 250)
        assert gain == pytest.approx(1.0)
        assert offset == pytest.approx(0.0)

    def test_correction(self):
        gain, offset = CalibrationData.compute_set_two_point(50, 48.7, 250, 251.3)
        corrected_200 = 200 * gain + offset
        hw_gain = (251.3 - 48.7) / (250 - 50)
        hw_offset = 48.7 - 50 * hw_gain
        actual = corrected_200 * hw_gain + hw_offset
        assert actual == pytest.approx(200.0, abs=0.0005)


class TestPersistence:
    def test_save_load_roundtrip(self, tmp_path):
        cal = CalibrationData()
        cal.set_channel("ua", "read", 1.05, -2.0)
        cal.set_channel("ig2", "read", 0.99, -0.08)
        cal.set_channel("ia_low", "read", 1.01, -0.05,
                        quality={"point_spread": 8.5})
        cal.meter_accuracy_pct["ua"] = 0.3

        path = tmp_path / "calibration.json"
        cal.save(path)
        loaded = CalibrationData.load(path)

        ua_cc = loaded.get_channel("ua", "read")
        assert ua_cc.gain == pytest.approx(1.05)
        assert ua_cc.offset == pytest.approx(-2.0)
        assert ua_cc.calibrated_at is not None

        ig2_cc = loaded.get_channel("ig2", "read")
        assert ig2_cc.gain == pytest.approx(0.99)
        assert ig2_cc.offset == pytest.approx(-0.08)

        ia_low_cc = loaded.get_channel("ia_low", "read")
        assert ia_low_cc.gain == pytest.approx(1.01)
        assert ia_low_cc.quality is not None
        assert ia_low_cc.quality["point_spread"] == pytest.approx(8.5)

        assert loaded.get_channel("ug1", "read").is_default()

        assert loaded.meter_accuracy_pct["ua"] == pytest.approx(0.3)
        assert loaded.meter_accuracy_pct["ig2"] == pytest.approx(1.0)

    @staticmethod
    def _warned(caplog) -> str:
        """The one warning a load left: whatever it did not take of the file
        no longer corrects a voltage of the tester."""
        said, = (record.getMessage() for record in caplog.records
                 if record.levelname == "WARNING")
        return said

    def test_load_missing_file(self, caplog):
        cal = CalibrationData.load(Path("/nonexistent/calibration.json"))
        assert cal.calibrated_channels_count() == 0
        assert self._warned(caplog).startswith("No calibration file at ")

    def test_load_corrupt_file(self, tmp_path, caplog):
        path = tmp_path / "calibration.json"
        path.write_text("{not valid json", encoding="utf-8")
        cal = CalibrationData.load(path)
        assert cal.calibrated_channels_count() == 0
        assert self._warned(caplog).startswith(f"Failed to parse calibration file {path}")

    def test_load_corrupt_value_degrades_channel_not_crash(self, tmp_path, caplog):
        """Valid JSON with a non-numeric gain (hand-edited or
        partially written) must degrade that channel to identity WITH a
        warning that names it, and leave the others and the start of the
        program alone."""
        data = {
            "version": 2,
            "channels": {
                "ua_read": {"gain": "oops", "offset": 0.0},
                "ug2_read": {"gain": 1.05, "offset": -0.3},
            },
        }
        path = tmp_path / "calibration.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        cal = CalibrationData.load(path)   # must not raise
        # corrupt channel -> identity default
        assert cal.channels["ua_read"].is_default()
        # healthy sibling channel still loads
        assert cal.channels["ug2_read"].gain == pytest.approx(1.05)
        assert self._warned(caplog).startswith(
            "Calibration channel ua_read has a corrupt value")

    def test_save_is_atomic_replace(self, tmp_path):
        """save() must go through tmp + os.replace — a crash
        mid-write must never leave a truncated calibration.json (the single
        source of every feedforward coefficient)."""
        from unittest.mock import patch
        cal = CalibrationData()
        path = tmp_path / "calibration.json"
        with patch("lm19.calibration.os.replace",
                   side_effect=os.replace) as repl:
            cal.save(path)
        repl.assert_called_once()
        src_arg, dst_arg = repl.call_args[0]
        assert Path(dst_arg) == path
        assert Path(src_arg) != path  # wrote to tmp first
        assert path.exists()
        # no leftover tmp file
        assert list(tmp_path.glob("*.tmp")) == []

    def test_migrate_v1_ia_read(self, tmp_path):
        """Loading a v1 file with ia_read should migrate to ia_low_read + ia_high_read."""
        v1_data = {
            "version": 1,
            "channels": {
                "ua_read": {"gain": 1.0, "offset": 0.0, "calibrated_at": None},
                "ia_read": {"gain": 1.03, "offset": -0.1, "calibrated_at": "2025-01-01T00:00:00"},
            },
        }
        path = tmp_path / "calibration.json"
        path.write_text(json.dumps(v1_data), encoding="utf-8")
        cal = CalibrationData.load(path)
        ia_low = cal.get_channel("ia_low", "read")
        ia_high = cal.get_channel("ia_high", "read")
        assert ia_low.gain == pytest.approx(1.03)
        assert ia_low.offset == pytest.approx(-0.1)
        assert ia_high.gain == pytest.approx(1.03)
        assert ia_high.offset == pytest.approx(-0.1)

    def test_save_version_2(self, tmp_path):
        cal = CalibrationData()
        path = tmp_path / "calibration.json"
        cal.save(path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        assert raw["version"] == 2
        assert "meter_accuracy_pct" in raw
        assert "ia_low_read" in raw["channels"]
        assert "ia_high_read" in raw["channels"]
        assert "ia_read" not in raw["channels"]


# ── SET derived from READ, and sent ahead of every setpoint ──


class TestReadInverse:
    """read_inverse(channel, value) — inverse of apply_read.

    Used as verify_target in the feedforward settle flow: the device
    reading expected when the physical value equals the target.
    """

    def test_default_identity(self):
        cal = CalibrationData()
        assert cal.read_inverse("ua", 200.0) == pytest.approx(200.0)

    def test_roundtrip_with_gain_offset(self):
        cal = CalibrationData()
        cal.set_channel("ua", "read", 1.02, -3.0)
        x = 200.0
        assert cal.apply_read("ua", cal.read_inverse("ua", x)) == pytest.approx(x, abs=5e-10)
        assert cal.read_inverse("ua", cal.apply_read("ua", x)) == pytest.approx(x, abs=5e-10)

    def test_ug1_negative_domain(self):
        cal = CalibrationData()
        cal.set_channel("ug1", "read", 0.99, 0.02)
        v = -6.0
        inv = cal.read_inverse("ug1", v)
        assert inv < 0.0
        assert cal.apply_read("ug1", inv) == pytest.approx(v, abs=5e-10)

    def test_ia_raises(self):
        # Currents are never commanded; range selection is ambiguous in
        # the physical domain — read_inverse("ia") must refuse loudly.
        cal = CalibrationData()
        with pytest.raises(ValueError):
            cal.read_inverse("ia", 10.0)

    def test_zero_gain_raises(self):
        cal = CalibrationData()
        cal.set_channel("ua", "read", 0.0, 0.0)
        with pytest.raises(ValueError):
            cal.read_inverse("ua", 100.0)


class TestDeriveSetFromRead:
    """derive_set_two_point — SET coefficients from (commanded, device
    reading) pairs through the READ calibration; no multimeter for SET.

    Hardware model used by the simulator below:
        DAC: physical = dac_gain * cmd + dac_offset
        ADC: reading r such that apply_read(r) == physical
    """

    @staticmethod
    def _device_reading(cmd, dac_gain, dac_offset, read_gain, read_offset):
        phys = dac_gain * cmd + dac_offset
        return (phys - read_offset) / read_gain

    def _derive(self, cal, channel, c_lo, c_hi, dac_gain, dac_offset):
        ch = cal.get_channel(channel, "read")
        r_lo = self._device_reading(c_lo, dac_gain, dac_offset, ch.gain, ch.offset)
        r_hi = self._device_reading(c_hi, dac_gain, dac_offset, ch.gain, ch.offset)
        return cal.derive_set_two_point(channel, c_lo, r_lo, c_hi, r_hi)

    def test_ideal_hardware_identity(self):
        cal = CalibrationData()
        gain, offset = self._derive(cal, "ua", 50.0, 250.0, 1.0, 0.0)
        assert gain == pytest.approx(1.0)
        assert offset == pytest.approx(0.0)

    def test_pure_dac_gain(self):
        cal = CalibrationData()
        gain, offset = self._derive(cal, "ua", 50.0, 250.0, 1.05, 0.0)
        assert gain == pytest.approx(1.0 / 1.05)
        assert offset == pytest.approx(0.0)

    def test_pure_dac_offset(self):
        cal = CalibrationData()
        gain, offset = self._derive(cal, "ua", 50.0, 250.0, 1.0, 3.0)
        assert gain == pytest.approx(1.0)
        assert offset == pytest.approx(-3.0)

    def test_adc_error_does_not_leak_into_set(self):
        # READ calibration must fully cancel the ADC error: derived SET
        # depends only on the DAC parameters.
        cal = CalibrationData()
        cal.set_channel("ua", "read", 1.02, -1.0)
        gain, offset = self._derive(cal, "ua", 50.0, 250.0, 1.04, 2.0)
        assert gain == pytest.approx(1.0 / 1.04)
        assert offset == pytest.approx(-2.0 / 1.04)

    def test_round_trip_compensates_dac(self):
        # apply_set with derived coefficients → physical equals desired.
        cal = CalibrationData()
        cal.set_channel("ua", "read", 0.98, 1.5)
        dac_gain, dac_offset = 1.03, -2.0
        gain, offset = self._derive(cal, "ua", 50.0, 250.0, dac_gain, dac_offset)
        cal.set_channel("ua", "set", gain, offset)
        desired = 200.0
        cmd = cal.apply_set("ua", desired)
        assert dac_gain * cmd + dac_offset == pytest.approx(desired, abs=5e-7)

    def test_degenerate_commanded_raises(self):
        cal = CalibrationData()
        with pytest.raises(ValueError):
            cal.derive_set_two_point("ua", 100.0, 99.0, 100.0, 201.0)

    def test_ug1_negative_domain(self):
        cal = CalibrationData()
        dac_gain, dac_offset = 0.98, -0.05
        gain, offset = self._derive(cal, "ug1", -2.0, -20.0, dac_gain, dac_offset)
        cal.set_channel("ug1", "set", gain, offset)
        cmd = cal.apply_set("ug1", -6.0)
        assert cmd < 0.0
        assert dac_gain * cmd + dac_offset == pytest.approx(-6.0, abs=5e-7)


class TestApplySetUg1Domain:
    """Canonical Ug1 domain in lm19/ is negative physical volts.

    SET_LIMITS must never clamp a negative bias toward 0 V — that is
    maximum anode current, the dangerous direction.
    """

    def test_limits_are_negative_domain(self):
        assert SET_LIMITS["ug1"] == (-24.0, 0.0)

    def test_negative_target_passes_unclamped(self):
        cal = CalibrationData()
        assert cal.apply_set("ug1", -6.0) == pytest.approx(-6.0)

    def test_clamp_at_max_bias(self):
        cal = CalibrationData()
        assert cal.apply_set("ug1", -30.0) == pytest.approx(-24.0)

    def test_positive_corrected_clamps_to_zero(self):
        # A correction that pushes the command above 0 V must clamp back
        # to 0 V, never command positive grid bias.
        cal = CalibrationData()
        cal.set_channel("ug1", "set", 1.0, 7.0)
        assert cal.apply_set("ug1", -6.0) == pytest.approx(0.0)


class TestLoadValidation:
    """Stored fits outside sanity bounds are reset on load — a SET
    coefficient corrects every command before it is sent, so a bad one
    (corrupted or hand-edited file) must not be silently obeyed."""

    @pytest.fixture()
    def load(self, tmp_path):
        """A calibration whose file holds these channels, as it is read."""
        def load(channels):
            path = tmp_path / "calibration.json"
            path.write_text(json.dumps({"version": 2, "channels": channels}), encoding="utf-8")
            return CalibrationData.load(path)
        return load

    def test_out_of_bounds_read_reset(self, load, caplog):
        cal = load({
            "ua_read": {"gain": 10.0, "offset": 0.0,
                        "calibrated_at": "2026-06-12T00:00:00"},
        })
        assert cal.get_channel("ua", "read").is_default()
        said, = (record.getMessage() for record in caplog.records)
        assert said.startswith("Calibration ua_read (gain=10.000000, offset=0.0000) is outside")

    def test_negative_ug1_set_gain_reset(self, load):
        # A negative ug1 SET gain would make apply_set("ug1", -6) clamp
        # to 0 V (max anode current) on every command.
        cal = load({
            "ug1_set": {"gain": -0.98, "offset": 0.1,
                        "calibrated_at": "2026-01-01T00:00:00"},
        })
        assert cal.get_channel("ug1", "set").is_default()

    def test_sane_fits_survive(self, load, caplog):
        cal = load({
            "ua_read": {"gain": 1.02, "offset": -3.0,
                        "calibrated_at": "2026-06-12T00:00:00"},
            "ug1_set": {"gain": 1.02, "offset": -0.05,
                        "calibrated_at": "2026-06-12T00:00:00"},
            "ia_low_read": {"gain": 0.99, "offset": -0.08,
                            "calibrated_at": "2026-06-12T00:00:00"},
        })
        assert cal.get_channel("ua", "read").gain == pytest.approx(1.02)
        assert cal.get_channel("ug1", "set").gain == pytest.approx(1.02)
        assert cal.get_channel("ia_low", "read").gain == pytest.approx(0.99)
        assert caplog.records == []


class TestSetFeedforwardNotice:
    """Loading a file with non-default SET coefficients says in the log that
    they correct every command the program sends."""

    @pytest.fixture()
    def said_of_a_set_gain(self, tmp_path, caplog):
        """What the log says of a file with this gain of the anode setpoint."""
        def said(set_gain):
            path = tmp_path / "calibration.json"
            path.write_text(json.dumps({"version": 2, "channels": {
                "ua_set": {"gain": set_gain, "offset": 0.0,
                           "calibrated_at": "2026-01-01T00:00:00"}}}), encoding="utf-8")
            with caplog.at_level("INFO", logger="lm19.calibration"):
                CalibrationData.load(path)
            assert caplog.text
            return caplog.text
        return said

    def test_nondefault_set_logs_notice(self, said_of_a_set_gain):
        out = said_of_a_set_gain(1.02)
        assert "working-point commands" in out
        assert "ua_set" in out

    def test_default_set_no_notice(self, said_of_a_set_gain):
        out = said_of_a_set_gain(1.0)
        assert "working-point commands" not in out


class TestIaRangeFlags:
    def test_flag_values_match_the_firmware_reply(self):
        # `?Rg;` → Rg=0 (20 mA range) / Rg=1 (200 mA range)
        assert IA_RANGE_20MA == 0
        assert IA_RANGE_200MA == 1
        assert IA_RANGES == frozenset({0, 1})


class TestSetInverse:
    """Where an output stands that was told a value as it is."""

    @pytest.mark.parametrize("channel, stands", [("ug1", -8.3), ("ua", 187.0), ("uh", 6.1)])
    def test_it_undoes_the_correction_of_a_command(self, channel: str, stands: float) -> None:
        cal = CalibrationData()
        assert cal.set_inverse(channel, stands) == stands
        cal.set_channel(channel, "set", gain=1.04, offset=-0.02)
        cal.set_channel(channel, "read", gain=0.9, offset=0.3)        # of the reading: not asked
        assert cal.set_inverse(channel, cal.apply_set(channel, stands)) == pytest.approx(stands)

    def test_the_limits_of_a_command_are_not_its_business(self) -> None:
        """A grid told -24 V by a weak output does not reach it."""
        cal = CalibrationData()
        cal.set_channel("ug1", "set", gain=1.06, offset=0.0)
        assert cal.set_inverse("ug1", -24.0) == pytest.approx(-24.0 / 1.06)

    def test_a_gain_of_nothing_is_an_error(self) -> None:
        cal = CalibrationData()
        cal.set_channel("ug1", "set", gain=0.0, offset=0.0)
        with pytest.raises(ValueError):
            cal.set_inverse("ug1", -24.0)


class TestAnOutputThatIsOff:
    """The line of a calibration runs through the voltages it was made at, and
    says "3 V" of an anode with nothing on it: so it stood in the live row, and
    as the screen of a triode in every point of its file."""

    @staticmethod
    def _offset_by(channel: str, volts: float) -> CalibrationData:
        cal = CalibrationData()
        cal.set_channel(channel, "read", 1.0, volts)
        return cal

    @pytest.mark.parametrize("channel, on", [("ua", 100.0), ("ug2", 100.0), ("uh", 6.0), ("ih", 0.5)])
    def test_reads_nothing(self, channel: str, on: float) -> None:
        cal = self._offset_by(channel, 0.03 * on)
        assert cal.apply_read(channel, 0.0) == 0.0
        assert cal.apply_read(channel, on) == pytest.approx(1.03 * on)

    @pytest.mark.parametrize("channel", ["ia", "ig2", "ug1"])
    def test_a_current_and_a_bias_keep_their_correction(self, channel: str) -> None:
        """A current of nothing is what its offset is there for, and the bias
        of 0 V is a point like any other."""
        cal = CalibrationData()
        for name in ({"ia": ("ia_low", "ia_high")}.get(channel, (channel,))):
            cal.set_channel(name, "read", 1.0, 0.25)
        more = {"ia_range": 0} if channel == "ia" else {}
        assert cal.apply_read(channel, 0.0, **more) == pytest.approx(0.25)
