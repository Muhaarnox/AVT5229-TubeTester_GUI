"""Pins for the single (top) status bar of MainWindow.

The window used to carry two status strips: the custom top bar (LED,
connection text, TX/RX) and a lazily created QMainWindow status bar that
held the warning indicator plus two transient messages. The bottom strip
was blank in normal operation, so the indicator moved up and the two
messages got permanent homes: what is wrong with a fitted model became a
warning category, the settings-load summary became a dialog.

Pins cover the layout contract (nothing left in the bottom bar, no
unnamed widget in the top one), the per-direction byte counters and both
relocated messages.
"""

import json
import re
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PySide6.QtWidgets import (
    QLabel,
    QPushButton,
    QStatusBar,
)

from app.heater_row import HeaterRow
from app.live_panel import LivePanel
from app.main_window_builders import _IO_COUNT_ZERO
from app.main_window_connection import MainWindowConnection, _RX_STALE_S
from app.model_words import fit_warning_lines
from i18n_setup import t
from app.status_line import StatusLine
from lm19.tube_model_base import (
    MODEL_WARN_DEMPWOLF_GRID_DEFAULTS,
    MODEL_WARN_NOT_CONVERGED,
)
from lm19.tube_sim import load_model, quick_triode

pytestmark = [pytest.mark.smoke_ui]


# ── Module local helpers ──

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Warning categories are declared at the call sites, so the list of keys
# the dialog needs is derived from the sources rather than retyped here.
_CATEGORY_CALL = re.compile(r"(?:warning_indicator\.tell|_warn)\(\s*\n?\s*[\"'](\w+)[\"']")
_STARTUP_CATEGORY = "startup"
# Fixed clock for the stale-tooltip boundary (real time() would make the
# threshold cases race).
_FROZEN_NOW = 1_700_000_000.0


class _CountersHost(MainWindowConnection):
    """Minimal host wearing the connection mixin's IO-stats slots."""

    def __init__(self) -> None:
        self.status_label = QLabel()
        self._line = StatusLine(self.status_label)
        self.tx_activity_label = QLabel()
        self.rx_activity_label = QLabel()
        self.tx_count_label = QLabel()
        self.rx_count_label = QLabel()
        self.connect_btn = QPushButton()
        self.live_panel = LivePanel()
        self.heater_row = HeaterRow()
        self.manual_tab = self.health_tab = self.calibration_tab = MagicMock()
        self._prev_tx = None
        self._prev_rx = None
        self._emergency_lock = True
        self.led_colors: list = []
        self.locked: list = []

    def _flash_io_activity(self, tx_changed: bool, rx_changed: bool) -> None:
        pass

    def _set_io_activity(self, label: QLabel, active: bool) -> None:
        pass

    def _set_connection_led(self, color: str) -> None:
        self.led_colors.append(color)

    def _set_write_controls_locked(self, locked: bool) -> None:
        self.locked.append(locked)


@pytest.fixture
def host(qapp):
    return _CountersHost()


@pytest.fixture
def frozen_time(monkeypatch):
    monkeypatch.setattr("app.main_window_connection.time.monotonic",
                        lambda: _FROZEN_NOW)
    return _FROZEN_NOW


# ── Layout contract ──────────────────────────────────────────────────

class TestBottomBarIsGone:

    def test_no_qmainwindow_status_bar_exists(self, window):
        """QMainWindow.statusBar() builds the strip on first access, so any
        surviving call materialises the empty bar again."""
        assert window.findChild(QStatusBar) is None


class TestTopBarComposition:

    @staticmethod
    def _layout_widgets(window) -> set:
        layout = window.top_status_bar.layout()
        out = set()
        for i in range(layout.count()):
            w = layout.itemAt(i).widget()
            if w is not None:
                out.add(id(w))
        return out

    def test_top_bar_holds_exactly_the_named_widgets(self, window):
        """Both directions: nothing expected is missing (the indicator did
        not stay behind in the status bar) and nothing unnamed rides in
        the bar."""
        expected = {
            "reset_all_btn", "outputs_warning_label", "conn_led",
            "status_label",
            "tx_activity_label", "tx_count_label",
            "rx_activity_label", "rx_count_label",
            "warning_indicator",
        }
        named = {id(getattr(window, name)) for name in expected}
        assert named == self._layout_widgets(window)

    def test_indicator_is_last_in_the_row(self, window):
        """Permanent-indicator position: after the stretch, at the right
        end — anywhere else and it drifts with the connection text."""
        layout = window.top_status_bar.layout()
        last = layout.itemAt(layout.count() - 1).widget()
        assert last is window.warning_indicator

    def test_indicator_starts_hidden(self, window):
        assert window.warning_indicator.isHidden()

    def test_counters_start_at_zero_without_caption(self, window):
        assert window.tx_count_label.text() == _IO_COUNT_ZERO
        assert window.rx_count_label.text() == _IO_COUNT_ZERO


# ── Byte counters ────────────────────────────────────────────────────

class TestByteCounters:

    def test_each_count_lands_on_its_own_label(self, host):
        """Asymmetric values: swapping the two assignments must be visible.
        And nothing but the count: the flashing TX/RX beside it names it."""
        host._on_io_stats(128, 96, None)
        assert host.tx_count_label.text() == "128"
        assert host.rx_count_label.text() == "96"

    def test_tooltip_stays_fresh_without_any_rx(self, host):
        host._on_io_stats(4, 0, None)
        assert host.rx_count_label.toolTip() == t('conn.Rx_bytes')

    def test_tooltip_fresh_just_below_threshold(self, host, frozen_time):
        host._on_io_stats(4, 2, frozen_time - (_RX_STALE_S - 1))
        assert host.rx_count_label.toolTip() == t('conn.Rx_bytes')

    def test_tooltip_stale_at_threshold(self, host, frozen_time):
        """Boundary equality: the age is reported at exactly the threshold."""
        host._on_io_stats(4, 2, frozen_time - _RX_STALE_S)
        assert host.rx_count_label.toolTip() == t(
            'conn.Rx_bytes_stale', delta=_RX_STALE_S)

    def test_tooltip_reports_the_actual_age(self, host, frozen_time):
        host._on_io_stats(4, 2, frozen_time - 42)
        assert host.rx_count_label.toolTip() == t(
            'conn.Rx_bytes_stale', delta=42)

    def test_tooltip_returns_to_fresh_after_traffic_resumes(
            self, host, frozen_time):
        """Negative space: the stale note must not stick once RX is live."""
        host._on_io_stats(4, 2, frozen_time - 30)
        assert host.rx_count_label.toolTip() != t('conn.Rx_bytes')
        host._on_io_stats(5, 3, frozen_time)
        assert host.rx_count_label.toolTip() == t('conn.Rx_bytes')


class TestDisconnectResetsCounters:

    def test_counters_and_tooltip_reset(self, host, frozen_time):
        host._on_io_stats(128, 96, frozen_time - 30)
        host._on_disconnected()
        assert host.tx_count_label.text() == _IO_COUNT_ZERO
        assert host.rx_count_label.text() == _IO_COUNT_ZERO
        assert host.rx_count_label.toolTip() == t('conn.Rx_bytes')


# ── Relocated messages ───────────────────────────────────────────────

class TestFitVerdictReachesIndicator:
    """What is wrong with the fit of a model stands in the indicator while the
    model stands on the plots, and leaves with it."""

    @staticmethod
    def _put_on_the_plots(window, *models) -> None:
        points = quick_triode("12AU7")[1]
        window.plot_mgr.series_models.clear()
        window.plot_mgr.points = [{**p, "series_id": 0} for p in points]
        for sid, model in enumerate(models, start=1):
            window.plot_mgr.series_models[sid] = model
            window.plot_mgr.series_labels[sid] = f"fit {sid}"
        window.plot_mgr.invalidate_cache()
        window.plot_mgr.render_all()

    @staticmethod
    def _model(*codes: str) -> object:
        return replace(load_model("12AU7"),
                       fit_warnings=tuple({"code": code} for code in codes))

    def test_a_fit_that_raised_nothing_is_no_warning(self, window):
        """Its verdict is not an entry of the warning indicator: the RMS
        stands in the label of the model series."""
        self._put_on_the_plots(window, self._model())
        assert "model_fit" not in window.warning_indicator.told

    def test_a_fit_with_something_to_tell_is_one_entry(self, window):
        """The model with its reasons, once — not a reason an entry."""
        poor = self._model(MODEL_WARN_NOT_CONVERGED,
                           MODEL_WARN_DEMPWOLF_GRID_DEFAULTS)
        self._put_on_the_plots(window, self._model(), poor)
        ((name, *reasons),) = [entry.splitlines() for entry
                               in window.warning_indicator.told["model_fit"]]
        assert name == "fit 2"
        assert reasons == fit_warning_lines(poor.fit_warnings)

    def test_it_leaves_with_the_model(self, window):
        self._put_on_the_plots(window, self._model(MODEL_WARN_NOT_CONVERGED))
        assert "model_fit" in window.warning_indicator.told
        window.plot_mgr.clear_series([1])
        assert "model_fit" not in window.warning_indicator.told


class TestWarningCategoriesAreTranslated:

    @staticmethod
    def _categories() -> set:
        found = {_STARTUP_CATEGORY}
        for path in sorted((_PROJECT_ROOT / "app").rglob("*.py")):
            src = path.read_text(encoding="utf-8")
            found.update(_CATEGORY_CALL.findall(src))
        return found

    def test_every_used_category_has_a_key(self):
        """Completeness from the source of truth (the call sites), not from
        a hand-kept list: a raw key renders as 'warnbar.category_x' in the
        dialog and nobody notices."""
        cats = self._categories()
        assert len(cats) >= 4, "category scan found nothing to check"
        missing = [c for c in sorted(cats)
                   if t(f"warnbar.category_{c}") == f"warnbar.category_{c}"]
        assert missing == []

class TestSettingsLoadUsesDialog:

    def test_load_summary_reaches_a_dialog(self, window, monkeypatch,
                                           tmp_path):
        """Call-site pin: with the status bar gone, the load summary must
        be shown some other way — dropping the call leaves the user with a
        silently partial restore."""
        path = tmp_path / "settings.json"
        path.write_text(
            json.dumps({"_schema_version": 1,
                        "plot": {"line_width": 2.0},
                        "bogus_key": 1}),
            encoding="utf-8")
        monkeypatch.setattr(
            "app.scan_settings_file.QFileDialog.getOpenFileName",
            lambda *a, **k: (str(path), ""))
        shown: list = []
        monkeypatch.setattr(
            "app.scan_settings_file.QMessageBox.warning",
            lambda parent, title, text, *a, **k: shown.append((title, text)))

        window.settings_file.load()

        assert len(shown) == 1
        title, text = shown[0]
        assert text.startswith(t('msg.Settings_loaded', version=1))
        assert t('msg.Settings_not_read', keys="bogus_key") in text
        assert title == t('menu.Load_scan_settings')
