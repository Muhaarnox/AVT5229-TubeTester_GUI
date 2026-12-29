"""Error-handling tests for config / refs / measurement loaders.

Verifies that corrupted or missing files don't crash and return
safe defaults.
"""

import json
import logging
from pathlib import Path

import pytest

from lm19 import app_config, data_paths
from lm19.calibration import CalibrationData
from lm19.config import load_device_limits, DEFAULT_LIMITS
from lm19.health_refs import (
    list_type_refs,
    load_type_ref,
    load_personal_baseline,
)


# ---------------------------------------------------------------------------
# config.py — load_device_limits
# ---------------------------------------------------------------------------

class TestLoadDeviceLimitsErrorHandling:
    def test_corrupted_device_json(self, tmp_path, monkeypatch):
        """Corrupted device.json should return DEFAULT_LIMITS without crashing."""
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        (config_dir / "device.json").write_text("{bad json!!!", encoding="utf-8")
        monkeypatch.setattr("lm19.config._resolve_paths", lambda: tmp_path)
        result = load_device_limits()
        assert result == DEFAULT_LIMITS

    def test_missing_device_json(self, tmp_path, monkeypatch):
        """Missing device.json should return DEFAULT_LIMITS."""
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        # No device.json file
        monkeypatch.setattr("lm19.config._resolve_paths", lambda: tmp_path)
        result = load_device_limits()
        assert result == DEFAULT_LIMITS

    def test_valid_device_json_merges(self, tmp_path, monkeypatch):
        """Valid device.json should merge into DEFAULT_LIMITS."""
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        (config_dir / "device.json").write_text(
            json.dumps({"ua_max": 999}), encoding="utf-8"
        )
        monkeypatch.setattr("lm19.config._resolve_paths", lambda: tmp_path)
        result = load_device_limits()
        assert result["ua_max"] == 999
        # Other defaults still present
        for key in DEFAULT_LIMITS:
            assert key in result


class TestAFileSavedInAnotherEncoding:
    """Notepad offers "Unicode": the bytes are no UTF-8, and the error of that
    is not the one of a text that is no JSON. The program did not start."""

    @pytest.fixture
    def root(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        (tmp_path / "config").mkdir()
        for name in ("app.json", "device.json", "calibration.json"):
            (tmp_path / "config" / name).write_text('{"ua_max": 999}', encoding="utf-16")
        monkeypatch.setattr("lm19.config._resolve_paths", lambda: tmp_path)
        return tmp_path

    @pytest.mark.parametrize("load, wanted", [
        (lambda root: app_config._load_json_or_empty(root / "config" / "app.json", "app"), {}),
        (lambda root: load_device_limits(), DEFAULT_LIMITS),
        (lambda root: CalibrationData.load(root / "config" / "calibration.json").calibrated_channels_count(), 0),
        (lambda root: data_paths.resolve_data_dir(root, "measurements_dir", "measurements").name, "measurements")],
        ids=["the settings", "the limits of the tester", "the calibration", "the folders"])
    def test_is_told_and_left(self, root: Path, load, wanted, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING):
            assert load(root) == wanted
        assert any(record.levelno == logging.WARNING for record in caplog.records)


# ---------------------------------------------------------------------------
# health_refs.py — corrupted ref files
# ---------------------------------------------------------------------------

class TestHealthRefsErrorHandling:
    def _setup_refs_dir(self, stores):
        """Create a config/health_refs/type/<tube>/ directory structure."""
        refs_dir = stores / "config" / "health_refs" / "type" / "6L6"
        refs_dir.mkdir(parents=True)
        return refs_dir

    def _setup_personal_dir(self, stores):
        """Create a config/health_refs/personal/<tube>/ directory structure."""
        personal_dir = stores / "config" / "health_refs" / "personal" / "6L6"
        personal_dir.mkdir(parents=True)
        return personal_dir

    def test_list_type_refs_skips_corrupted(self, stores):
        """Corrupted JSON in type refs should be skipped, not crash."""
        refs_dir = self._setup_refs_dir(stores)
        (refs_dir / "good.json").write_text(
            json.dumps({"ref_id": "good", "active": True, "timestamp": "2024-01-01"}),
            encoding="utf-8",
        )
        (refs_dir / "bad.json").write_text("NOT JSON{{{", encoding="utf-8")
        result = list_type_refs("6L6")
        # Should get 1 valid ref, bad one skipped
        valid_ids = [r.get("ref_id") for r in result]
        assert "good" in valid_ids
        assert len(result) == 1

    def test_load_type_ref_corrupted_returns_none(self, stores):
        """Corrupted type ref file should return None."""
        refs_dir = self._setup_refs_dir(stores)
        (refs_dir / "broken.json").write_text("{{{invalid", encoding="utf-8")
        result = load_type_ref("6L6", "broken")
        assert result is None

    def test_load_type_ref_missing_returns_none(self, stores):
        """Missing type ref file should return None."""
        self._setup_refs_dir(stores)
        result = load_type_ref("6L6", "nonexistent")
        assert result is None

    def test_load_personal_baseline_corrupted_returns_none(self, stores):
        """Corrupted personal baseline should return None."""
        personal_dir = self._setup_personal_dir(stores)
        (personal_dir / "L1.json").write_text("bad json!", encoding="utf-8")
        result = load_personal_baseline("6L6", "L1")
        assert result is None

    def test_load_personal_baseline_missing_returns_none(self, stores):
        """Missing personal baseline should return None."""
        self._setup_personal_dir(stores)
        result = load_personal_baseline("6L6", "L1")
        assert result is None
