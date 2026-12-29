"""Tests for _read_measurement_point, _robust_average, and outlier detection."""

from unittest.mock import patch

import pytest

from tests.scan_test_helpers import (
    _make_mock_client,
    _get_param_default,
    CalibrationData,
    ScanRange, ScanSettings, run_scan,
    _read_measurement_point, _robust_average,
)
from lm19.protocol import Snapshot
from lm19.scan.events import COUNT_READ_AGAIN, COUNT_UNSTABLE, SCAN_EVENT_SUMMARY


def _script_samples(client, rows, *, er=0):
    """One snapshot per sample — the firmware frame the reader takes; each
    row is (Ia, Ig2, Ua, Ug1, Ug2, Uh, Ih) in wire units."""
    client.get_snapshot.side_effect = [
        Snapshot(ua=ua, ug2=ug2, uh=uh, ih=ih, ug1=ug1, ia=ia, ig2=ig2, ia_range=0, er=er)
        for ia, ig2, ua, ug1, ug2, uh, ih in rows]


@pytest.mark.usefixtures("no_waiting")
class TestReadMeasurementPoint:
    """Tests for _read_measurement_point with Ia/Ig2 averaging."""

    def test_single_sample(self):
        """With ia_samples=1, one snapshot is read."""
        client = _make_mock_client()
        # one frame: Ia, Ig2, Ua, Ug1, Ug2, Uh, Ih
        _script_samples(client, [(500, 10, 250, 600, 250, 63, 30)])
        point = _read_measurement_point(client, calibration=CalibrationData(), ia_samples=1)
        assert point["ia"] == pytest.approx(5.0)  # 500 * 0.01
        assert point["ig2"] == pytest.approx(0.10)  # 10 / 100
        assert point["ua"] == pytest.approx(250.0)
        assert point["er"] == 0
        assert client.get_snapshot.call_count == 1

    def test_averaging_3_samples(self):
        """With ia_samples=3, robust averaging (median) is used."""
        client = _make_mock_client()
        # 3 frames: (Ia, Ig2, Ua, Ug1, Ug2, Uh, Ih) x 3
        _script_samples(client, [
            (490, 8, 250, 600, 250, 63, 30),   # sample 1
            (500, 10, 250, 600, 250, 63, 30),  # sample 2
            (510, 12, 250, 600, 250, 63, 30),  # sample 3
        ])
        point = _read_measurement_point(client, calibration=CalibrationData(), ia_samples=3)
        assert point["ia"] == pytest.approx(5.0)  # median(490,500,510)*0.01 = 500*0.01
        assert point["ig2"] == pytest.approx(0.10)  # median(8,10,12)/100 = 10/100
        # 3 snapshots
        assert client.get_snapshot.call_count == 3

    def test_ia_samples_zero_treated_as_one(self):
        """ia_samples=0 should behave as ia_samples=1 (safety clamp)."""
        client = _make_mock_client()
        _script_samples(client, [(500, 10, 250, 600, 250, 63, 30)])
        point = _read_measurement_point(client, calibration=CalibrationData(), ia_samples=0)
        assert point["ia"] == pytest.approx(5.0)
        assert point["ig2"] == pytest.approx(0.10)
        # max(0, 1) = 1 → same as single sample: 1 snapshot
        assert client.get_snapshot.call_count == 1


@pytest.mark.usefixtures("no_waiting")
class TestReadMeasurementPointSnapshot:
    """The point is built from snapshots alone: every channel of a sample
    comes from the same frame, the error mask is the last frame's, and no
    single query is sent."""

    def test_channels_follow_their_own_frames_and_nothing_else_is_queried(self):
        client = _make_mock_client()
        client.get_snapshot.side_effect = [
            Snapshot(ua=100, ug2=50, uh=63, ih=30, ug1=200, ia=1000, ig2=10, ia_range=0, er=0),
            Snapshot(ua=120, ug2=70, uh=61, ih=32, ug1=240, ia=1100, ig2=14, ia_range=0, er=4),
            Snapshot(ua=140, ug2=90, uh=65, ih=34, ug1=280, ia=1200, ig2=18, ia_range=0, er=2),
        ]
        point = _read_measurement_point(client, calibration=CalibrationData(), ia_samples=3)
        assert point["ua"] == pytest.approx(120.0)
        assert point["ug2"] == pytest.approx(70.0)
        assert point["uh"] == pytest.approx(6.3)
        assert point["ih"] == pytest.approx(0.32)
        assert point["ug1"] == pytest.approx(-2.4)
        assert point["ia"] == pytest.approx(11.0)  # median of 10.0, 11.0, 12.0
        assert point["ig2"] == pytest.approx(0.14)
        assert point["er"] == 2, "the error mask is the last frame's"
        assert client.get_snapshot.call_count == 3
        client.get_param.assert_not_called()
        client.get_ia_real.assert_not_called()


def _two_slot_cal():
    """Distinct per-range fits: ×2 on the 20 mA slot, ×3 on the 200 mA slot."""
    cal = CalibrationData()
    cal.set_channel("ia_low", "read", 2.0, 0.0)
    cal.set_channel("ia_high", "read", 3.0, 0.0)
    return cal


@pytest.mark.usefixtures("no_waiting")
class TestReadMeasurementPointIaRange:
    """Each Ia sample is calibrated with the range flag the firmware reports
    for it in the same snapshot, not with a range guessed from the value."""

    IA_RAW = 1600          # 16.00 mA — legal on both ranges
    OTHERS = {"ua": 250, "ug2": 250, "uh": 63, "ih": 30, "ug1": 600, "ig2": 10, "er": 0}

    def _client(self, ia_samples):
        """One scripted snapshot per sample; the single reads answer with
        other numbers so a reader still on them cannot pass."""
        client = _make_mock_client()
        client.get_snapshot.side_effect = [
            Snapshot(**self.OTHERS, ia=raw, ia_range=flag) for raw, flag in ia_samples]
        client.get_ia_real.side_effect = [(9999, 1 - flag) for _, flag in ia_samples]
        return client

    @pytest.mark.parametrize("flag, factor", [(0, 2.0), (1, 3.0)])
    def test_flag_selects_the_slot_inside_the_hysteresis_band(self, flag, factor):
        client = self._client([(self.IA_RAW, flag)])
        point = _read_measurement_point(client, _two_slot_cal(), ia_samples=1)
        assert point["ia"] == pytest.approx(16.0 * factor)
        assert point["ia_range"] == flag
        assert client.get_snapshot.call_count == 1
        client.get_ia_real.assert_not_called()
        client.get_param.assert_not_called()

    def test_samples_are_calibrated_one_by_one_before_averaging(self):
        """A range switch inside a two-sample burst (plain mean below the
        median threshold): 32 and 48 mA calibrated samples → 40; calibrating
        the averaged raw value with either slot alone gives 32 or 48."""
        client = self._client([(self.IA_RAW, 0), (self.IA_RAW, 1)])
        point = _read_measurement_point(client, _two_slot_cal(), ia_samples=2)
        assert point["ia"] == pytest.approx((32.0 + 48.0) / 2)
        assert "ia_range" not in point, "mixed ranges → no single range tag"

    def test_uniform_burst_tags_the_point_with_its_range(self):
        client = self._client([(self.IA_RAW, 1)] * 3)
        point = _read_measurement_point(client, _two_slot_cal(), ia_samples=3)
        assert point["ia"] == pytest.approx(48.0)
        assert point["ia_range"] == 1

    def test_range_tag_follows_the_kept_samples_after_outlier_rejection(self):
        """The one rejected spike came from the other range; the survivors
        agree on theirs — the tag must describe what the value is made of."""
        client = self._client([(500, 0), (500, 0), (500, 0), (500, 0),
                               (9000, 1),                 # the spike
                               (500, 0), (500, 0), (500, 0)])
        point = _read_measurement_point(
            client, _two_slot_cal(), ia_samples=5, ia_outlier_ratio=2.0,
            ia_outlier_reread_samples=3)
        assert point["ia"] == pytest.approx(10.0)  # 5.00 mA × 2
        assert point["ia_range"] == 0


class TestRobustAverage:
    """Tests for _robust_average helper."""

    def test_single_value(self):
        assert _robust_average([5.0]) == pytest.approx(5.0)

    def test_two_values_mean(self):
        assert _robust_average([4.0, 6.0]) == pytest.approx(5.0)

    def test_three_values_median(self):
        """3 values: median (middle element)."""
        assert _robust_average([1.0, 5.0, 100.0]) == pytest.approx(5.0)

    def test_empty_returns_zero(self):
        """Empty list should return 0.0 (defensive guard)."""
        assert _robust_average([]) == pytest.approx(0.0)

    def test_four_values_median(self):
        """4 values: true median of [1,5,6,100] = (5+6)/2 = 5.5."""
        assert _robust_average([1.0, 5.0, 6.0, 100.0]) == pytest.approx(5.5)

    def test_five_values_trimmed_mean(self):
        """5 values: drop min+max, mean of middle 3."""
        vals = [1.0, 4.9, 5.0, 5.1, 100.0]
        assert _robust_average(vals) == pytest.approx(5.0)

    def test_seven_values_trimmed_mean(self):
        """7 values: drop min+max, mean of middle 5."""
        vals = [0.1, 4.8, 4.9, 5.0, 5.1, 5.2, 99.0]
        expected = (4.8 + 4.9 + 5.0 + 5.1 + 5.2) / 5.0
        assert _robust_average(vals) == pytest.approx(expected)


@pytest.mark.usefixtures("no_waiting")
class TestReadMeasurementPointOutlier:
    """Tests for outlier detection and re-read in _read_measurement_point."""

    def test_outlier_triggers_reread(self):
        """Spike in Ia (range-switch) triggers N extra reads; result uses robust avg."""
        client = _make_mock_client()
        # 3 initial frames: one has a spike (12530 raw → 125.3 mA)
        # Then 3 re-reads (normal values)
        _script_samples(client, [
            (1710, 300, 270, 1210, 270, 63, 30),    # sample 1: ia=17.10
            (12530, 300, 270, 1210, 270, 63, 30),   # sample 2: ia=125.30 SPIKE
            (1740, 300, 270, 1210, 270, 63, 30),    # sample 3: ia=17.40
            # outlier detected: max/min = 125.3/17.1 > 2.0 → re-read 3 more
            (1720, 300, 270, 1210, 270, 63, 30),    # sample 4: ia=17.20
            (1730, 300, 270, 1210, 270, 63, 30),    # sample 5: ia=17.30
            (1725, 300, 270, 1210, 270, 63, 30),    # sample 6: ia=17.25
        ])
        point = _read_measurement_point(
            client, calibration=CalibrationData(), ia_samples=3,
            ia_outlier_ratio=2.0)
        # Pool [17.10, 125.30, 17.40, 17.20, 17.30, 17.25]: MAD rejection
        # drops only the spike → mean of the five survivors = 17.25
        assert point["ia"] == pytest.approx(17.25, abs=0.0005)
        assert client.get_snapshot.call_count == 6

    def test_no_outlier_no_reread(self):
        """Normal readings: no re-read, still uses robust averaging (median for 3)."""
        client = _make_mock_client()
        _script_samples(client, [
            (1710, 300, 270, 1210, 270, 63, 30),
            (1720, 300, 270, 1210, 270, 63, 30),
            (1730, 300, 270, 1210, 270, 63, 30),
        ])
        point = _read_measurement_point(
            client, calibration=CalibrationData(), ia_samples=3,
            ia_outlier_ratio=2.0)
        # Median of [17.10, 17.20, 17.30] = 17.20
        assert point["ia"] == pytest.approx(17.20, abs=0.005)
        assert client.get_snapshot.call_count == 3

    def test_low_current_no_outlier_check(self):
        """Near-zero Ia: max/min ratio is high but max is below floor → no re-read."""
        client = _make_mock_client()
        _script_samples(client, [
            (1, 0, 50, 2000, 50, 63, 30),     # ia=0.01
            (3, 0, 50, 2000, 50, 63, 30),     # ia=0.03
            (2, 0, 50, 2000, 50, 63, 30),     # ia=0.02
        ])
        point = _read_measurement_point(
            client, calibration=CalibrationData(), ia_samples=3,
            ia_outlier_ratio=2.0)
        # max(0.01, 0.03, 0.02) = 0.03 < floor (0.5) → no re-read
        assert client.get_snapshot.call_count == 3
        # Median of [0.01, 0.02, 0.03] = 0.02
        assert point["ia"] == pytest.approx(0.02, abs=0.0005)

    def test_collapsed_sample_detected(self):
        """A sample collapsing far below the floor (bad contact) is an outlier.

        The floor gates on max, not min: gating on min would skip the check
        entirely here and let the worst instability pass unreported.
        """
        client = _make_mock_client()
        _script_samples(client, [
            (2000, 300, 270, 1210, 270, 63, 30),   # sample 1: ia=20.00
            (20, 300, 270, 1210, 270, 63, 30),     # sample 2: ia=0.20 COLLAPSE
            (2010, 300, 270, 1210, 270, 63, 30),   # sample 3: ia=20.10
            # max/min = 100 > 2.0 → re-read 3 more
            (2020, 300, 270, 1210, 270, 63, 30),   # sample 4: ia=20.20
            (2030, 300, 270, 1210, 270, 63, 30),   # sample 5: ia=20.30
            (2040, 300, 270, 1210, 270, 63, 30),   # sample 6: ia=20.40
        ])
        point = _read_measurement_point(
            client, calibration=CalibrationData(), ia_samples=3,
            ia_outlier_ratio=2.0)
        assert client.get_snapshot.call_count == 6
        # Pool [20.00, 0.20, 20.10, 20.20, 20.30, 20.40]: only the collapsed
        # sample is far from the median → mean of the rest = 20.20
        assert point["ia"] == pytest.approx(20.20, abs=0.0005)

    def test_zero_sample_detected_without_zero_division(self):
        """Ia reading exactly 0 → undefined ratio, treated as an outlier."""
        client = _make_mock_client()
        _script_samples(client, [
            (1500, 300, 270, 1210, 270, 63, 30),   # sample 1: ia=15.00
            (0, 300, 270, 1210, 270, 63, 30),      # sample 2: ia=0.00
            (1510, 300, 270, 1210, 270, 63, 30),   # sample 3: ia=15.10
            (1520, 300, 270, 1210, 270, 63, 30),   # re-read 1
            (1530, 300, 270, 1210, 270, 63, 30),   # re-read 2
            (1540, 300, 270, 1210, 270, 63, 30),   # re-read 3
        ])
        point = _read_measurement_point(
            client, calibration=CalibrationData(), ia_samples=3,
            ia_outlier_ratio=2.0)
        assert client.get_snapshot.call_count == 6
        # Pool [15.00, 0.00, 15.10, 15.20, 15.30, 15.40]: the zero is
        # rejected, the four good highs are not → mean = 15.20
        assert point["ia"] == pytest.approx(15.20, abs=0.0005)

    def test_collapse_below_floor_not_checked(self):
        """Whole point below the floor: near-zero noise, ratio means nothing."""
        client = _make_mock_client()
        _script_samples(client, [
            (40, 0, 50, 2000, 50, 63, 30),    # ia=0.40 (below floor)
            (5, 0, 50, 2000, 50, 63, 30),     # ia=0.05
            (40, 0, 50, 2000, 50, 63, 30),    # ia=0.40
        ])
        point = _read_measurement_point(
            client, calibration=CalibrationData(), ia_samples=3,
            ia_outlier_ratio=2.0)
        assert client.get_snapshot.call_count == 3
        assert point["ia"] == pytest.approx(0.40, abs=0.0005)

    def test_ratio_exactly_at_threshold_does_not_trigger(self):
        """spread == ratio is not an outlier (strict >), one LSB more is."""
        at_threshold = _make_mock_client()
        _script_samples(at_threshold, [
            (1000, 0, 250, 1210, 175, 63, 30),    # ia=10.00
            (2000, 0, 250, 1210, 175, 63, 30),    # ia=20.00 → ratio exactly 2.0
            (1000, 0, 250, 1210, 175, 63, 30),
        ])
        _read_measurement_point(
            at_threshold, calibration=CalibrationData(), ia_samples=3,
            ia_outlier_ratio=2.0)
        assert at_threshold.get_snapshot.call_count == 3

        above = _make_mock_client()
        _script_samples(above, [
            (1000, 0, 250, 1210, 175, 63, 30),    # ia=10.00
            (2001, 0, 250, 1210, 175, 63, 30),    # ia=20.01 → just above
            (1000, 0, 250, 1210, 175, 63, 30),
            (1000, 0, 250, 1210, 175, 63, 30),
            (1000, 0, 250, 1210, 175, 63, 30),
            (1000, 0, 250, 1210, 175, 63, 30),
        ])
        _read_measurement_point(
            above, calibration=CalibrationData(), ia_samples=3,
            ia_outlier_ratio=2.0)
        assert above.get_snapshot.call_count == 6

    def test_reread_batch_size_is_honoured(self):
        """The extra batch is ia_outlier_reread_samples, not ia_samples."""
        client = _make_mock_client()
        _script_samples(client, [
            (1710, 300, 270, 1210, 270, 63, 30),    # ia=17.10
            (12530, 300, 270, 1210, 270, 63, 30),   # ia=125.30 SPIKE
            (1740, 300, 270, 1210, 270, 63, 30),    # ia=17.40
            (1720, 300, 270, 1210, 270, 63, 30),    # single re-read
        ])
        point = _read_measurement_point(
            client, calibration=CalibrationData(), ia_samples=3,
            ia_outlier_ratio=2.0, ia_outlier_reread_samples=1)
        assert client.get_snapshot.call_count == 4
        # Pool of 4 → spike rejected, mean of [17.10, 17.40, 17.20] = 17.233
        assert point["ia"] == pytest.approx(17.2333, abs=0.0005)

    def test_reread_zero_warns_without_extra_reads(self):
        """0 = diagnostics only: no extra batch, robust average of what we have."""
        client = _make_mock_client()
        _script_samples(client, [
            (1710, 300, 270, 1210, 270, 63, 30),
            (12530, 300, 270, 1210, 270, 63, 30),
            (1740, 300, 270, 1210, 270, 63, 30),
        ])
        stats = {}
        point = _read_measurement_point(
            client, calibration=CalibrationData(), ia_samples=3,
            ia_outlier_ratio=2.0, ia_outlier_reread_samples=0, stats=stats)
        assert client.get_snapshot.call_count == 3
        # Counter still fires — the point is still flagged as unstable.
        # No "unstable" counter though: a pool of 3 gives rejection nothing
        # to work with, so that verdict would just restate the detection.
        assert stats == {COUNT_READ_AGAIN: 1}
        # Nothing rejected → median of [17.10, 125.30, 17.40] = 17.40
        assert point["ia"] == pytest.approx(17.40, abs=0.005)

    def test_floor_holds_for_degenerate_ratio(self):
        """ratio < 1 fires on every armed point, but the floor still gates.

        max/min is >= 1 by construction, so any ratio below 1 means "always".
        Below the floor there is nothing to judge, so it must stay silent.
        """
        client = _make_mock_client()
        _script_samples(client, [
            (40, 0, 50, 2000, 50, 63, 30),    # ia=0.40 (below floor)
            (10, 0, 50, 2000, 50, 63, 30),    # ia=0.10
            (40, 0, 50, 2000, 50, 63, 30),    # ia=0.40
        ])
        _read_measurement_point(
            client, calibration=CalibrationData(), ia_samples=3,
            ia_outlier_ratio=0.5)
        assert client.get_snapshot.call_count == 3

    def test_floor_boundary_is_strict(self):
        """max == floor does not arm the check; one LSB above it does."""
        at_floor = _make_mock_client()
        _script_samples(at_floor, [
            (50, 0, 50, 2000, 50, 63, 30),    # ia=0.50 == floor
            (5, 0, 50, 2000, 50, 63, 30),     # ia=0.05
            (50, 0, 50, 2000, 50, 63, 30),    # ia=0.50
        ])
        _read_measurement_point(
            at_floor, calibration=CalibrationData(), ia_samples=3,
            ia_outlier_ratio=2.0)
        assert at_floor.get_snapshot.call_count == 3

        above = _make_mock_client()
        _script_samples(above, [
            (51, 0, 50, 2000, 50, 63, 30),    # ia=0.51 > floor
            (5, 0, 50, 2000, 50, 63, 30),     # ia=0.05
            (51, 0, 50, 2000, 50, 63, 30),    # ia=0.51
            (51, 0, 50, 2000, 50, 63, 30),    # re-read 1
            (51, 0, 50, 2000, 50, 63, 30),    # re-read 2
            (51, 0, 50, 2000, 50, 63, 30),    # re-read 3
        ])
        _read_measurement_point(
            above, calibration=CalibrationData(), ia_samples=3,
            ia_outlier_ratio=2.0)
        assert above.get_snapshot.call_count == 6

    def test_outlier_disabled(self):
        """ia_outlier_ratio=0: no re-read even with spike, but still robust avg for n>=3."""
        client = _make_mock_client()
        _script_samples(client, [
            (1710, 300, 270, 1210, 270, 63, 30),
            (12530, 300, 270, 1210, 270, 63, 30),
            (1740, 300, 270, 1210, 270, 63, 30),
        ])
        point = _read_measurement_point(
            client, calibration=CalibrationData(), ia_samples=3,
            ia_outlier_ratio=0.0)
        # No re-read, but n=3 → median of [17.10, 125.30, 17.40] = 17.40
        assert point["ia"] == pytest.approx(17.40, abs=0.005)
        assert client.get_snapshot.call_count == 3

    def test_two_samples_no_outlier_check(self):
        """ia_samples=2: outlier check skipped (needs >= 3), plain mean used."""
        client = _make_mock_client()
        _script_samples(client, [
            (1710, 300, 270, 1210, 270, 63, 30),
            (12530, 300, 270, 1210, 270, 63, 30),
        ])
        point = _read_measurement_point(
            client, calibration=CalibrationData(), ia_samples=2,
            ia_outlier_ratio=2.0)
        # n=2 → plain mean: (17.10 + 125.30) / 2 = 71.20
        assert point["ia"] == pytest.approx(71.20, abs=0.005)
        assert client.get_snapshot.call_count == 2


@pytest.mark.usefixtures("no_waiting")
class TestOutlierRejection:
    """MAD rejection of the pool + the control pass after it."""

    def test_rejects_the_spike_not_the_scatter(self):
        from lm19.scan.io import _reject_outlier_indices
        # One spike among samples that scatter by a few LSB: the spike must
        # go and nothing else, or the value drifts toward the median.
        vals = [17.10, 125.30, 17.40, 17.20, 17.30, 17.25]
        kept, rejected = _reject_outlier_indices(vals)
        assert rejected == [1]
        assert kept == [0, 2, 3, 4, 5]

    def test_rejects_two_correlated_spikes(self):
        """Two spikes on the same side — the case a trimmed mean cannot fix."""
        from lm19.scan.io import _reject_outlier_indices
        vals = [5.00, 40.00, 5.10, 41.00, 5.05, 5.00]
        kept, rejected = _reject_outlier_indices(vals)
        assert rejected == [1, 3]
        assert sum(vals[i] for i in kept) / len(kept) == pytest.approx(5.0375, abs=5e-5)

    def test_zero_mad_keeps_quantization_scatter(self):
        """MAD = 0 must not turn one LSB of scatter into an outlier.

        A pool of near-identical samples collapses MAD to zero, and with a
        bare k*MAD tolerance every sample but the median would be thrown
        away — that is what the absolute floor is for.
        """
        from lm19.scan.io import _reject_outlier_indices
        kept, rejected = _reject_outlier_indices([7.0, 7.0, 7.0, 7.02, 7.0])
        assert rejected == []
        assert len(kept) == 5
        # ... while a real spike in the same zero-MAD pool still goes
        kept, rejected = _reject_outlier_indices([7.0, 7.0, 7.0, 7.02, 90.0])
        assert rejected == [4]

    def test_majority_always_survives(self):
        """The rule can never strip the pool down to a couple of samples.

        Half the deviations are <= MAD by definition of a median, and the
        tolerance is >= 3 MADs — so no distribution, however wild, leaves
        a minority to average. Pinned on pools built to break it.
        """
        from lm19.scan.io import _reject_outlier_indices
        wild_pools = [
            [5.0, 5.02, 5.04, 80.0, 200.0, 400.0],   # half far away
            [5.0, 5.0, 5.0, 100.0, 200.0, 400.0],    # MAD = 0, half far
            [0.0, 0.0, 900.0, 900.0],                # two clusters
            [1.0, 2.0, 4.0, 8.0, 16.0, 32.0],        # no cluster at all
        ]
        for vals in wild_pools:
            kept, _rejected = _reject_outlier_indices(vals)
            assert len(kept) >= (len(vals) + 1) // 2, vals

    def test_small_pool_is_left_alone(self):
        """Below the keep floor there is nothing to reject from."""
        from lm19.scan.io import _reject_outlier_indices
        kept, rejected = _reject_outlier_indices([1.0, 9.0, 1.0])
        assert rejected == []
        assert kept == [0, 1, 2]

    def test_ig2_follows_the_rejected_ia_positions(self):
        """A transient corrupts the whole sample, not the Ia channel alone."""
        client = _make_mock_client()
        _script_samples(client, [
            (1000, 100, 250, 1210, 175, 63, 30),    # ia=10.00 ig2=1.00
            (9000, 900, 250, 1210, 175, 63, 30),    # SPIKE: ia=90.00 ig2=9.00
            (1000, 100, 250, 1210, 175, 63, 30),
            (1000, 100, 250, 1210, 175, 63, 30),
            (1000, 100, 250, 1210, 175, 63, 30),
            (1000, 100, 250, 1210, 175, 63, 30),
        ])
        point = _read_measurement_point(
            client, calibration=CalibrationData(), ia_samples=3,
            ia_outlier_ratio=2.0)
        assert point["ia"] == pytest.approx(10.00, abs=0.0005)
        # Ig2 averaged over the same five surviving samples — 9.00 dropped
        assert point["ig2"] == pytest.approx(1.00, abs=0.0005)

    def test_unstable_point_counted_after_rejection(self):
        """Scatter that rejection cannot clean is reported, not hidden."""
        client = _make_mock_client()
        _script_samples(client, [
            (500, 0, 250, 1210, 175, 63, 30),     # 5.00
            (1500, 0, 250, 1210, 175, 63, 30),    # 15.00
            (500, 0, 250, 1210, 175, 63, 30),     # 5.00
            (1500, 0, 250, 1210, 175, 63, 30),    # 15.00
            (500, 0, 250, 1210, 175, 63, 30),     # 5.00
            (1500, 0, 250, 1210, 175, 63, 30),    # 15.00
        ])
        stats = {}
        point = _read_measurement_point(
            client, calibration=CalibrationData(), ia_samples=3,
            ia_outlier_ratio=2.0, stats=stats)
        # Nothing stands out from this scatter → nothing rejected → median
        assert point["ia"] == pytest.approx(10.00, abs=0.0005)
        assert stats == {COUNT_READ_AGAIN: 1, COUNT_UNSTABLE: 1}

    def test_cleaned_point_is_not_counted_unstable(self):
        """The discriminator: one spike, cleanly removed → no unstable flag."""
        client = _make_mock_client()
        _script_samples(client, [
            (1000, 0, 250, 1210, 175, 63, 30),
            (9000, 0, 250, 1210, 175, 63, 30),    # single spike
            (1000, 0, 250, 1210, 175, 63, 30),
            (1000, 0, 250, 1210, 175, 63, 30),
            (1000, 0, 250, 1210, 175, 63, 30),
            (1000, 0, 250, 1210, 175, 63, 30),
        ])
        stats = {}
        _read_measurement_point(
            client, calibration=CalibrationData(), ia_samples=3,
            ia_outlier_ratio=2.0, stats=stats)
        assert stats == {COUNT_READ_AGAIN: 1}


@pytest.mark.usefixtures("no_waiting")
class TestScanSummaryCompleteness:
    """The emitted scan_summary carries exactly the declared fields.

    Key set derived from the TypedDict, not hand-listed: a counter added
    to ``_ScanSummary`` but never emitted fails here.
    """

    def test_summary_event_matches_typed_dict(self):
        from lm19.scan.events import _ScanSummary
        client = _make_mock_client()
        client.get_param.side_effect = _get_param_default(100)
        events = []
        settings = ScanSettings(
            ua=ScanRange(100, 100, 0),
            ug1=ScanRange(-2.0, -2.0, 0),
            ug2=ScanRange(0, 0, 0),
            uh=6.3, ih=0.3, is_triode=True,
            calibration=CalibrationData(),
        )
        run_scan(client, settings, progress=events.append)
        summary = [e for e in events if e.get("event") == SCAN_EVENT_SUMMARY]
        assert len(summary) == 1
        assert set(summary[0]) == set(_ScanSummary.__annotations__)


@pytest.mark.usefixtures("no_waiting")
class TestScanForwardsOutlierSettings:
    """run_scan must hand its own outlier settings to the read helper.

    The unit tests above prove the helper honours its arguments; only a
    call-site spy proves the caller supplies them.
    """

    def test_run_scan_forwards_ratio_and_reread(self):
        client = _make_mock_client()
        client.get_param.side_effect = _get_param_default(100)
        seen = []

        def _spy(*args, **kwargs):
            seen.append(kwargs)
            return {"ua": 100.0, "ug1": -2.0, "ug2": 0.0, "ia": 5.0,
                    "ig2": 0.0, "uh": 6.3, "ih": 0.3, "er": 0}

        settings = ScanSettings(
            ua=ScanRange(100, 100, 0),
            ug1=ScanRange(-2.0, -2.0, 0),
            ug2=ScanRange(0, 0, 0),
            uh=6.3, ih=0.3, is_triode=True,
            calibration=CalibrationData(),
            ia_samples=3,
            ia_outlier_ratio=1.7,          # all three differ from each
            ia_outlier_reread_samples=7,   # other and from the defaults
        )
        with patch("lm19.scan.runner._read_measurement_point", _spy):
            run_scan(client, settings)

        assert seen, "read helper was never called"
        assert seen[0]["ia_outlier_ratio"] == 1.7
        assert seen[0]["ia_outlier_reread_samples"] == 7
