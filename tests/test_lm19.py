"""Unit tests for misc lm19 modules: measurements, config."""

from pathlib import Path

import pytest

from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
)


# ======================================================================
# Measurements save/load tests
# ======================================================================


class TestMeasurements:
    """Test measurement save/load logic."""

    def test_stored_name(self):
        from lm19.io_utils import stored_name
        assert stored_name("ECC83") == "ECC83"
        assert stored_name("test/bad:name") == "test_bad_name"
        assert stored_name("") == "unknown"
        assert stored_name("  ") == "unknown"

    def test_measurement_filename(self):
        from lm19.measurements import _measurement_filename
        fname = _measurement_filename("L001", "2026-01-15", "test_run")
        assert fname.endswith(".json")
        assert "L001" in fname
        assert "2026-01-15" in fname
        assert "test_run" in fname

    @pytest.mark.parametrize("part", ["name", "lamp_id"])
    def test_a_long_name_is_cut_in_the_name_of_the_file_alone(self, stores, part):
        """With a name of 280 signs nothing was saved ("Invalid argument"),
        and "Retry" could not help."""
        from lm19.health_measurements import list_health_entries, save_health_measurement
        from lm19.measurements import list_measurement_entries, save_measurement
        record = {"tube_type": "ECC83", "lamp_id": "L1", "name": "run",
                  "timestamp": "2026-02-15T12:00:00",
                  "points": [{"ua": 250, "ug1": -2.0, "ia": 1.2}], part: "a long word " * 24}
        for save in (save_measurement, save_health_measurement):
            twice = [save("ECC83", record["lamp_id"], dict(record)) for _ in range(2)]
            assert len(set(twice)) == 2 and all(path.exists() for path in twice)
        kept = [entry["data"] for entry in list_measurement_entries()] + list_health_entries("ECC83")
        assert [one[part] for one in kept] == [record[part]] * 4

    @pytest.mark.smoke
    @pytest.mark.smoke_data
    def test_save_and_load(self, tmp_path):
        """Save and load a measurement using temp directory."""
        import lm19.measurements as mmod
        from unittest.mock import patch

        with patch.object(mmod, '_root', return_value=Path(tmp_path)):
            measurement = {
                "tube_type": "ECC83",
                "lamp_id": "L001",
                "timestamp": "2026-02-15T12:00:00",
                "name": "test",
                "points": [{"ua": 250, "ug1": -2.0, "ia": 1.2}],
            }
            path = mmod.save_measurement("ECC83", "L001", measurement)
            assert path.exists()

            loaded = [e["data"] for e in mmod.list_measurement_entries()]
            assert len(loaded) == 1
            assert loaded[0]["lamp_id"] == "L001"
            assert len(loaded[0]["points"]) == 1

    def test_unreadable_file_does_not_kill_listing(self, tmp_path):
        """One file that is not UTF-8 does not take the listing down: the
        records next to it are listed."""
        import lm19.measurements as mmod
        from unittest.mock import patch

        with patch.object(mmod, '_root', return_value=Path(tmp_path)):
            m = {"lamp_id": "L001", "timestamp": "t1", "name": "a",
                 "points": []}
            saved = mmod.save_measurement("ECC83", "L001", m)
            # plant a non-UTF8 file next to the valid one
            broken = saved.parent / "broken.json"
            broken.write_bytes(bytes([0xFF, 0xFE, 0x00]) + b"broken")

            entries = mmod.list_measurement_entries()
            assert any(e.get("lamp_id") == "L001" for e in entries)

    def test_duplicate_save_no_overwrite(self, tmp_path):
        """Saving same measurement twice should not overwrite."""
        import lm19.measurements as mmod
        from unittest.mock import patch

        with patch.object(mmod, '_root', return_value=Path(tmp_path)):
            m = {"lamp_id": "L001", "timestamp": "t1", "name": "a", "points": []}
            p1 = mmod.save_measurement("ECC83", "L001", m)
            p2 = mmod.save_measurement("ECC83", "L001", m)
            assert p1 != p2
            assert p1.exists()
            assert p2.exists()

    def test_save_imported_measurement_filename_no_timestamp(self, tmp_path):
        """Imported files should use import_<source> naming without timestamp."""
        import lm19.measurements as mmod
        from unittest.mock import patch

        with patch.object(mmod, '_root', return_value=Path(tmp_path)):
            m = {
                "tube_type": "ECC83",
                "lamp_id": "L001",
                "timestamp": "2026-02-22T12:00:00",
                "name": "from_file",
                "points": [],
            }
            p = mmod.save_imported_measurement(
                "ECC83",
                "L001",
                m,
                source="csv",
                source_stem="my_data",
            )
            assert p.name == "L001__import_csv__my_data.json"

    def test_save_imported_measurement_no_overwrite(self, tmp_path):
        """Saving imported measurement twice should add numeric suffix."""
        import lm19.measurements as mmod
        from unittest.mock import patch

        with patch.object(mmod, '_root', return_value=Path(tmp_path)):
            m = {"lamp_id": "L001", "name": "n", "points": []}
            p1 = mmod.save_imported_measurement(
                "ECC83", "L001", m, source="utd", source_stem="el84_250"
            )
            p2 = mmod.save_imported_measurement(
                "ECC83", "L001", m, source="utd", source_stem="el84_250"
            )
            assert p1 != p2
            assert p2.name.endswith("_1.json")


# ======================================================================
# Config / LampConfig tests
# ======================================================================


class TestLampConfig:
    """Test LampConfig loading and basic properties."""

    def test_load_lamps_non_empty(self):
        from lm19.config import load_lamps
        lamps = load_lamps()
        assert len(lamps) > 0

    def test_find_lamp(self):
        from lm19.config import load_lamps, find_lamp
        lamps = load_lamps()
        lamp = find_lamp(lamps, "ECC83")
        assert lamp is not None
        assert lamp.topology == TOPOLOGY_TRIODE

    def test_all_lamps_have_socket(self):
        """Every lamp should have a socket field (possibly empty string)."""
        from lm19.config import load_lamps
        lamps = load_lamps()
        for lamp in lamps:
            assert lamp.socket is not None, f"{lamp.tube_type} missing socket"

    def test_pentode_ranges_include_ug2(self):
        """Every pentode lamp has a range of the screen voltage."""
        from lm19.config import load_lamps
        lamps = load_lamps()
        pentodes = [l for l in lamps if l.topology == TOPOLOGY_PENTODE]
        assert pentodes, "the catalogue holds no pentode"
        assert [l.tube_type for l in pentodes if "ug2" not in l.ranges] == []
