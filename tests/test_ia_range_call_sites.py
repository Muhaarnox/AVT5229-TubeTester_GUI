"""Call-site pins: every place the application reads the measured values
takes them from one ``LM19Serial.get_snapshot()`` (firmware ``?:Ms;``),
corrects each by its own channel, and Ia by the range flag of that very
snapshot.

A value corrected as another one is off by a percent or two on a real bench
and looks like the tube: here every channel has a gain of its own.

The discriminating scenario is the same everywhere: 16.00 mA on the wire is
a legal reading on both ranges (hysteresis band 14.7–16.5 mA); with ×2 on
the ia_low slot and ×3 on ia_high the flag alone decides between 32 and 48.
The fake's single queries answer with other numbers, so a call site still
on ``?:Ia;`` + ``?Rg;`` or on the single ``?:X;`` reads, or one picking the
slot by value, fails here.
"""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import MagicMock

import pytest

from app.trip_words import why_nothing_is_read
from app.workers import live_reading
from i18n_setup import t
from lm19.app_config import AppConfig
from lm19.calibration import CHANNEL_UH
from lm19.constants import IA_RANGE_20MA, IA_RANGE_200MA
from lm19.label_formats import format_label
from lm19.protocol import ERR_OVERIA, Snapshot, encode_uh
from lm19.safe_reset import ProtectionStands
from lm19.scan.events import COMM_ABORT
from tests._fake_device import READ_GAINS, FreeWire, a_correction_of_its_own_for_each, remembers

IA_RAW = 1600
CALIBRATED = {IA_RANGE_20MA: 32.0, IA_RANGE_200MA: 48.0}
# The other snapshot fields, each a different number (wire units), what they
# decode to, and what each is by its own correction.
SNAPSHOT_FIELDS_RAW = {"ua": 100, "ug2": 150, "uh": 63, "ih": 30, "ug1": 200, "ig2": 12, "er": 0}
SNAPSHOT_DECODED = {"ua": 100.0, "ug2": 150.0, "uh": 6.3, "ih": 0.30, "ug1": -2.0, "ig2": 0.12}
SNAPSHOT_PHYSICAL = {key: READ_GAINS[key] * value for key, value in SNAPSHOT_DECODED.items()}
STALE_SINGLE = 777          # what the single ``?:X;`` reads answer
STALE_IA_RAW = 999          # what the ``?:Ia;`` + ``?Rg;`` transaction answers


def _snapshot(flag: int) -> Snapshot:
    return Snapshot(**SNAPSHOT_FIELDS_RAW, ia=IA_RAW, ia_range=flag)


def _other_flag(flag: int) -> int:
    return IA_RANGE_200MA if flag == IA_RANGE_20MA else IA_RANGE_20MA


def _client(flag: int) -> MagicMock:
    """Open client: the snapshot carries 16.00 mA with the given range flag
    and a distinct value per field; the single reads answer with other
    numbers and the other flag, so a call site still on them cannot pass."""
    client = MagicMock()
    client.is_open.return_value = True
    client.get_snapshot.return_value = _snapshot(flag)
    client.get_param.side_effect = lambda name, real=False: 0 if name == "Er" else STALE_SINGLE
    client.ask_setpoint.side_effect = lambda name: client.get_param(name, real=False)
    client.get_ia_real.return_value = (STALE_IA_RAW, _other_flag(flag))
    return client


class TestManualTab:
    @staticmethod
    def _tab(client):
        from app.manual_tab import ManualTab
        return ManualTab(
            get_client=lambda: client,
            get_app_config=lambda: AppConfig(),
            get_calibration=a_correction_of_its_own_for_each,
            get_write_locked=lambda: False,
            on_add_to_main_plot=lambda pts: None,
            get_current_lamp=lambda: None, get_hw_busy=lambda: None)

    @pytest.mark.parametrize("flag", [IA_RANGE_20MA, IA_RANGE_200MA])
    def test_take_point_calibrates_by_the_flag_and_tags_the_point(self, qapp, flag):
        client = _client(flag)
        tab = self._tab(client)
        tab._take_point()
        assert len(tab.manual_points) == 1
        point = tab.manual_points[0]
        assert point["ia"] == pytest.approx(CALIBRATED[flag])
        assert point["ia_range"] == flag
        for key, value in SNAPSHOT_PHYSICAL.items():
            assert point[key] == pytest.approx(value), key
        # nothing else goes into its file: the error register is none of it
        assert set(point) == {*SNAPSHOT_PHYSICAL, "ia", "ia_range"}
        client.get_snapshot.assert_called_once()
        client.get_ia_real.assert_not_called()
        # (which anode it is of, the snapshot does not tell)
        client.get_param.assert_called_once_with("An")

    def test_no_point_is_taken_over_a_trip(self, qapp, monkeypatch):
        """The tester has taken everything off: a point of 0 V and 0 mA went
        into the table without a word."""
        said = []
        monkeypatch.setattr("app.manual_tab.QMessageBox.warning", lambda *args: said.append(args[-1]))
        client = _client(IA_RANGE_20MA)
        client.get_snapshot.return_value = replace(client.get_snapshot.return_value, er=ERR_OVERIA)
        tab = self._tab(client)
        tab._take_point()
        assert tab.manual_points == [] and tab.points_table.rowCount() == 0
        assert said == [t("msg.Failed_to_take_point", error=why_nothing_is_read(ProtectionStands(ERR_OVERIA)))]

    @pytest.mark.parametrize("flag", [IA_RANGE_20MA, IA_RANGE_200MA])
    def test_live_chart_point_calibrates_by_the_flag(self, qapp, flag):
        tab = self._tab(_client(flag))
        tab.update_live_params({"ua": 100, "ug1": 200, "ug2": 0, "uh": 63,
                                "ih": 30, "ia": IA_RAW, "ia_range": flag,
                                "ig2": 0, "an": 1, "er": 0})
        assert tab.chart.ia.data[-1] == pytest.approx(CALIBRATED[flag])


class TestCalibrationTab:
    @staticmethod
    def _tab(client):
        from app.calibration_tab import CalibrationTab
        return CalibrationTab(
            get_client=lambda: client,
            get_calibration=a_correction_of_its_own_for_each,
            app_config=AppConfig(), get_write_locked=lambda: False, get_hw_busy=lambda: None)

    @pytest.mark.parametrize("flag,label_key", [
        (IA_RANGE_20MA, "cal.Ia_range_20"), (IA_RANGE_200MA, "cal.Ia_range_200")])
    def test_live_row_calibrates_by_the_flag_and_names_the_range(
            self, qapp, flag, label_key):
        from app.calibration_tab import ALL_READ_CHANNELS
        client = _client(flag)
        tab = self._tab(client)
        tab.update_live_params(live_reading(client))
        row = ALL_READ_CHANNELS.index("ia")
        raw_text = tab.live_table.item(row, 1).text()
        assert raw_text == t("cal.Live_raw_with_range", raw="16.00 mA",
                             range=t(label_key))
        assert tab.live_table.item(row, 2).text() == f"{CALIBRATED[flag]:.2f} mA"
        client.get_snapshot.assert_called_once()
        client.get_ia_real.assert_not_called()
        # other rows keep the plain format and come from the same snapshot
        ua_row = ALL_READ_CHANNELS.index("ua")
        assert tab.live_table.item(ua_row, 1).text() == "100.0 V"
        ug2_row = ALL_READ_CHANNELS.index("ug2")
        assert tab.live_table.item(ug2_row, 1).text() == "150.0 V"

    def test_every_live_channel_is_a_snapshot_field(self):
        """The live table reads its rows off the snapshot by channel name."""
        from app.calibration_tab import ALL_READ_CHANNELS
        assert set(ALL_READ_CHANNELS) <= set(Snapshot.__dataclass_fields__)


@pytest.mark.usefixtures("no_waiting")
class TestScanProtectionEvent:
    """``run_scan``'s protection telemetry reads Ia through the transaction.
    The firmware zeroing the Ua setpoint (hardware protection) raises
    ProtectionError in the settle path, which emits the event."""

    @pytest.mark.parametrize("flag", [IA_RANGE_20MA, IA_RANGE_200MA])
    def test_protection_event_ia_follows_the_flag(self, flag):
        from lm19.scan import ScanRange, ScanSettings, run_scan
        client, calibration = _client(flag), a_correction_of_its_own_for_each()

        def get_param_side(name, real=False):
            if name == "Ua":
                return 0           # real reads 0 and the setpoint was zeroed
            if name == "Uh":
                return encode_uh(calibration.read_inverse(CHANNEL_UH, 6.3))
            return 0 if name == "Er" else 100

        client.get_param.side_effect = get_param_side
        remembers(client)
        events = []
        settings = ScanSettings(
            ua=ScanRange(100, 100, 0), ug1=ScanRange(-2.0, -2.0, 0),
            ug2=ScanRange(0, 0, 0), uh=6.3, ih=0.0, is_triode=True,
            ua_settle_per_volt_s=0.0, ua_settle_base_s=0.0,
            ua_tolerance=1.0, ua_retries=1,
            ug1_settle_per_volt_s=0.0, ug1_settle_base_s=0.0,
            ug1_tolerance=999.0, ug1_retries=1,
            ug2_settle_per_volt_s=0.0, ug2_settle_base_s=0.0,
            ug2_tolerance=999.0, ug2_retries=1,
            ia_samples=1, calibration=calibration, comm_retries=0,
        )
        run_scan(client, settings, progress=events.append,
                 on_comm_error=lambda question: COMM_ABORT)
        prot = [e for e in events if e.get("event") == "protection"]
        assert prot, "the zeroed setpoint must trip the protection path"
        assert prot[0]["ia"] == pytest.approx(CALIBRATED[flag])
        # the telemetry is the snapshot's frame, not the single read that
        # tripped the settle (it answered 0)
        for key, value in SNAPSHOT_PHYSICAL.items():
            assert prot[0][key] == pytest.approx(value), key


class TestMainWindowLiveSnapshot:
    """End to end: a real ParamPoller snapshot from a fake tester reaches the
    main window's slot and every live consumer shows the Ia calibrated by
    the snapshot's range flag — the dict contract between the poller and
    its three readers is exercised as one path, not per module."""

    class _Tester(FreeWire):
        """Fake device at 16.00 mA on the 200 mA range (poller-only surface)."""

        def is_open(self):
            return True

        def get_param(self, name, real=False):
            return {"An": 1, "Er": 0}.get(name, STALE_SINGLE)

        def get_ia_real(self):
            return STALE_IA_RAW, IA_RANGE_20MA

        def get_snapshot(self):
            return _snapshot(IA_RANGE_200MA)

    def test_poller_snapshot_reaches_every_live_panel_calibrated_by_flag(self, window):
        from app import workers
        snapshots = []
        poller = workers.ParamPoller(self._Tester(), interval_ms=0)
        poller.updated.connect(lambda d: (snapshots.append(d), poller.stop()))
        poller._execute()
        assert snapshots and snapshots[0]["ia_range"] == IA_RANGE_200MA

        window.calibration = a_correction_of_its_own_for_each()
        window._update_live_params(snapshots[0])
        shown = f"{CALIBRATED[IA_RANGE_200MA]:.2f}"          # 48.00, never 32.00
        assert shown in window.live_panel.lbl_ia.text()
        assert shown in window.health_tab.live_panel.lbl_ia.text()
        assert window.manual_tab.chart.ia.data[-1] == pytest.approx(CALIBRATED[IA_RANGE_200MA])
        wrong = f"{CALIBRATED[IA_RANGE_20MA]:.2f}"
        assert wrong not in window.live_panel.lbl_ia.text()
        physical = {**SNAPSHOT_PHYSICAL, "ia": CALIBRATED[IA_RANGE_200MA]}
        for panel in (window.live_panel, window.health_tab.live_panel, window.manual_tab.live_panel):
            for key, value in physical.items():
                told = getattr(panel, f"lbl_{key}").text()
                assert format_label(f"{key}_unit", value) in told, (key, told)
        assert window.manual_tab.chart.ig2.data[-1] == pytest.approx(physical["ig2"])


class TestCalibrationTabPreviewByRange:
    """The coefficient preview of an ia_low / ia_high row averages only the
    live samples the firmware took on that row's range."""

    def _tab_with_samples(self, qapp, flags):
        from app.calibration_tab import CalibrationTab, _CHANNEL_ROWS
        client = _client(flags[0])
        it = iter(flags)
        client.get_snapshot.side_effect = lambda: _snapshot(next(it))
        tab = CalibrationTab(get_client=lambda: client, get_calibration=a_correction_of_its_own_for_each,
                             app_config=AppConfig(), get_write_locked=lambda: False, get_hw_busy=lambda: None)
        # keep the default preview depth (5): a stale flag left behind by a
        # row change must still be inside the window to be caught
        return tab, client, _CHANNEL_ROWS

    def test_row_previews_only_its_own_range_samples(self, qapp):
        flags = [IA_RANGE_20MA, IA_RANGE_200MA, IA_RANGE_20MA, IA_RANGE_200MA, IA_RANGE_200MA]
        tab, client, rows = self._tab_with_samples(qapp, flags)
        tab.coeff_table.setCurrentCell(rows.index(("ia_high", "read")), 0)
        for _ in flags:
            tab.update_live_params(live_reading(client))
        assert list(tab._ia_range_buffer) == flags
        tab.gain_spin.setValue(1.1)
        tab.offset_spin.setValue(0.0)
        # three samples of 16.00 mA on the 200 mA range → 17.60; all five
        # samples would carry the same mean here, so the count the label
        # reports (N=3, not 5) is the discriminating part
        assert tab.preview_label.text() == t(
            "cal.Preview_result", raw="16.00", result="17.60", unit="mA", n=3)

    def test_row_without_samples_of_its_range_shows_nothing(self, qapp):
        flags = [IA_RANGE_20MA] * 3
        tab, client, rows = self._tab_with_samples(qapp, flags)
        tab.coeff_table.setCurrentCell(rows.index(("ia_high", "read")), 0)
        for _ in flags:
            tab.update_live_params(live_reading(client))
        assert tab.preview_label.text() == ""

    def test_selecting_another_row_drops_the_range_flags_with_the_samples(self, qapp):
        """Stale flags paired with fresh samples would misfile them."""
        tab, client, rows = self._tab_with_samples(qapp, [IA_RANGE_200MA] * 3)
        tab.coeff_table.setCurrentCell(rows.index(("ia_high", "read")), 0)
        for _ in range(3):
            tab.update_live_params(live_reading(client))
        assert tab.preview_label.text() != ""
        tab.coeff_table.setCurrentCell(rows.index(("ia_low", "read")), 0)
        it = iter([IA_RANGE_20MA] * 3)
        client.get_snapshot.side_effect = lambda: _snapshot(next(it))
        for _ in range(3):
            tab.update_live_params(live_reading(client))
        assert list(tab._ia_range_buffer) == [IA_RANGE_20MA] * 3
        expected = 16.0 * tab.gain_spin.value() + tab.offset_spin.value()
        assert tab.preview_label.text() == t(
            "cal.Preview_result", raw="16.00", result=f"{expected:.2f}", unit="mA", n=3)
