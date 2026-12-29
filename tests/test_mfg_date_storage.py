"""Tests for mfg_date round-trip through measurements & health storage."""

import json

from lm19 import measurements, health_measurements
from lm19.io_utils import write_json


# ---------------------------------------------------------------------------
# Scan measurements
# ---------------------------------------------------------------------------

class TestScanMfgDate:
    def test_list_measurement_entries_includes_mfg_date(self):
        m = {
            "timestamp": "2026-05-11T12:00:00",
            "tube_type": "EL84",
            "lamp_id": "L1",
            "name": "scan",
            "mfg_date": "1965-11",
            "points": [{"ua": 250, "ug1": -7, "ug2": 250, "ia": 48, "ig2": 5}],
        }
        measurements.save_measurement("EL84", "L1", m)
        entries = measurements.list_measurement_entries()
        assert len(entries) == 1
        assert entries[0]["mfg_date"] == entries[0]["data"]["mfg_date"] == "1965-11"

    def test_list_measurement_entries_empty_when_missing(self):
        m = {
            "timestamp": "2026-05-11T12:00:00",
            "tube_type": "EL84",
            "lamp_id": "L1",
            "name": "scan",
            "points": [{"ua": 250, "ug1": -7, "ug2": 250, "ia": 48, "ig2": 5}],
        }
        measurements.save_measurement("EL84", "L1", m)
        entries = measurements.list_measurement_entries()
        assert entries[0]["mfg_date"] == "" and "mfg_date" not in entries[0]["data"]


# ---------------------------------------------------------------------------
# Health measurements
# ---------------------------------------------------------------------------

class TestHealthMfgDate:
    def test_list_health_entries_propagates_mfg_date(self):
        m = {
            "timestamp": "2026-05-11T12:00:00",
            "tube_type": "EL84",
            "lamp_id": "L1",
            "name": "main",
            "mfg_date": "1980-03",
            "health": {"index": 87.0},
        }
        health_measurements.save_health_measurement("EL84", "L1", m)
        entries = health_measurements.list_health_entries("EL84")
        assert len(entries) == 1
        # Health entries are raw data dicts — mfg_date at root.
        assert entries[0].get("mfg_date") == "1980-03"


# ---------------------------------------------------------------------------
# Backwards compat: old files without mfg_date
# ---------------------------------------------------------------------------

class TestBackwardsCompat:
    def test_legacy_scan_file_loads_cleanly(self):
        """A pre-mfg_date JSON file must still load without errors."""
        legacy = {
            "timestamp": "2020-01-01T00:00:00",
            "tube_type": "EL84",
            "lamp_id": "L_old",
            "name": "legacy",
            "points": [{"ua": 200, "ug1": -6, "ug2": 200, "ia": 40, "ig2": 4}],
        }
        # written as the old program wrote it: no date, no schema version
        path = measurements.measurement_path(
            "EL84", "L_old", legacy["timestamp"], legacy["name"])
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, legacy)
        assert "_schema_version" not in json.loads(path.read_text(encoding="utf-8"))
        entries = measurements.list_measurement_entries()
        assert entries[0]["mfg_date"] == ""
        assert entries[0]["lamp_id"] == "L_old"
