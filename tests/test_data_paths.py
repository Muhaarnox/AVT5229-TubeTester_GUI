"""Tests for configurable data directory resolution."""

from __future__ import annotations

import ast
import json
import logging
from pathlib import Path
from typing import List, Set

import pytest

from lm19 import (
    data_paths, health_measurements, health_refs, measurements, tube_reference,
)
from lm19.config import LampConfig, LampRange
from lm19.constants import TOPOLOGY_PENTODE
from tests import _source_cache


def _make_lamp() -> LampConfig:
    """Datasheet values deliberately differ from the stored ref below, so a
    ref the resolver cannot reach shows up as different numbers, not just a
    different label."""
    return LampConfig(
        tube_type="EL84", socket="B", anodes=1, warmup_s=120,
        topology=TOPOLOGY_PENTODE, uh=6.3, ih=0.76, ug1=-7.3, ua=250.0,
        ia=36.0, ug2=250.0, ig2=5.5, s=9.0, r=40.0, k=19.0,
        ranges={"ua": LampRange(0, 250, 10)}, limits={},
    )


def _write_app_json(anchor: Path, payload: dict) -> None:
    cfg_dir = anchor / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "app.json").write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture(autouse=True)
def _reset_warning_cache():
    data_paths._reset_warning_cache()
    yield
    data_paths._reset_warning_cache()


class TestResolveDataDir:
    def test_default_when_key_missing(self, tmp_path: Path) -> None:
        _write_app_json(tmp_path, {"some_other_key": "value"})
        result = data_paths.resolve_data_dir(tmp_path, "measurements_dir", "measurements")
        assert result == (tmp_path / "measurements").resolve()
        assert result.exists()

    def test_default_when_value_empty(self, tmp_path: Path) -> None:
        _write_app_json(tmp_path, {"measurements_dir": ""})
        result = data_paths.resolve_data_dir(tmp_path, "measurements_dir", "measurements")
        assert result == (tmp_path / "measurements").resolve()

    def test_default_when_app_json_missing(self, tmp_path: Path) -> None:
        result = data_paths.resolve_data_dir(tmp_path, "measurements_dir", "measurements")
        assert result == (tmp_path / "measurements").resolve()
        assert result.exists()

    def test_relative_path_resolves_against_anchor(self, tmp_path: Path) -> None:
        _write_app_json(tmp_path, {"measurements_dir": "data/raw"})
        result = data_paths.resolve_data_dir(tmp_path, "measurements_dir", "measurements")
        assert result == (tmp_path / "data" / "raw").resolve()
        assert result.exists()

    def test_absolute_path_used_as_is(self, tmp_path: Path) -> None:
        target = tmp_path / "elsewhere" / "scans"
        _write_app_json(tmp_path, {"measurements_dir": str(target)})
        result = data_paths.resolve_data_dir(tmp_path, "measurements_dir", "measurements")
        assert result == target.resolve()
        assert result.exists()

    def test_auto_create_logs_warning(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING, logger="lm19.data_paths"):
            data_paths.resolve_data_dir(tmp_path, "measurements_dir", "measurements")
        assert any("auto-created" in r.getMessage() for r in caplog.records)

    def test_warning_fires_once_per_path(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="lm19.data_paths"):
            data_paths.resolve_data_dir(tmp_path, "measurements_dir", "measurements")
            data_paths.resolve_data_dir(tmp_path, "measurements_dir", "measurements")
        warns = [r for r in caplog.records if "auto-created" in r.getMessage()]
        assert len(warns) == 1

    def test_no_warning_when_dir_exists(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        (tmp_path / "measurements").mkdir()
        with caplog.at_level(logging.WARNING, logger="lm19.data_paths"):
            data_paths.resolve_data_dir(tmp_path, "measurements_dir", "measurements")
        assert not any("auto-created" in r.getMessage() for r in caplog.records)

    def test_corrupt_json_falls_back_to_default(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        (tmp_path / "config").mkdir()
        (tmp_path / "config" / "app.json").write_text("{ broken", encoding="utf-8")
        with caplog.at_level(logging.WARNING, logger="lm19.data_paths"):
            result = data_paths.resolve_data_dir(tmp_path, "measurements_dir", "measurements")
        assert result == (tmp_path / "measurements").resolve()
        assert any("Failed to read" in r.getMessage() for r in caplog.records)


class TestMeasurementsIntegration:
    def test_save_uses_configured_relative_path(self, stores: Path) -> None:
        _write_app_json(stores, {"measurements_dir": "custom_meas"})

        point = {"ua": 250.0, "ug1": -8.0, "ia": 20.0}
        path = measurements.save_measurement(
            "EL84",
            "L1",
            {
                "timestamp": "2026-05-12T10:00:00",
                "tube_type": "EL84",
                "lamp_id": "L1",
                "name": "rel-test",
                "points": [point],
            },
        )
        assert (stores / "custom_meas" / "EL84").exists()
        assert path.is_file()
        assert "custom_meas" in str(path)

    def test_save_uses_absolute_path(self, stores: Path) -> None:
        external = stores / "external_root"
        _write_app_json(stores, {"measurements_dir": str(external)})

        path = measurements.save_measurement(
            "6N3P",
            "L9",
            {
                "timestamp": "2026-05-12T10:00:00",
                "tube_type": "6N3P",
                "lamp_id": "L9",
                "name": "abs-test",
                "points": [{"ua": 100.0, "ug1": -1.0, "ia": 5.0}],
            },
        )
        assert external.exists()
        assert "external_root" in str(path)


class TestHealthMeasurementsIntegration:
    def test_save_uses_configured_relative_path(self, stores: Path) -> None:
        _write_app_json(stores, {"health_measurements_dir": "custom_health"})

        path = health_measurements.save_health_measurement(
            "EL84",
            "L1",
            {
                "timestamp": "2026-05-12T10:00:00",
                "tube_type": "EL84",
                "lamp_id": "L1",
                "name": "h-rel",
                "health": {"index": 80.0},
            },
        )
        assert (stores / "custom_health" / "EL84").exists()
        assert "custom_health" in str(path)

    def test_save_uses_absolute_path(self, stores: Path) -> None:
        external = stores / "external_health"
        _write_app_json(stores, {"health_measurements_dir": str(external)})

        path = health_measurements.save_health_measurement(
            "EL84",
            "L1",
            {
                "timestamp": "2026-05-12T10:00:00",
                "tube_type": "EL84",
                "lamp_id": "L1",
                "name": "h-abs",
                "health": {"index": 80.0},
            },
        )
        assert external.exists()
        assert "external_health" in str(path)


class TestHealthRefsIntegration:
    """Call-site pins: both ref halves must route through the config key.

    ``type`` and ``personal`` are twins with separate dir helpers — a fix
    applied to one says nothing about the other, so each is pinned on its
    own. The custom-path cases are what discriminate: with the key honoured
    the file lands under the configured root, with the old hardcoded
    ``<anchor>/config/health_refs`` it does not.
    """

    def test_default_keeps_legacy_layout_when_key_missing(self, stores: Path) -> None:
        """Installs predating the key keep their existing refs."""
        _write_app_json(stores, {"some_other_key": "value"})

        type_path = health_refs.save_type_ref("EL84", "nos_a", {"id": "nos_a"})
        pers_path = health_refs.save_personal_baseline("EL84", "L1", {"lamp_id": "L1"})

        assert type_path == stores / "config" / "health_refs" / "type" / "EL84" / "nos_a.json"
        assert pers_path == stores / "config" / "health_refs" / "personal" / "EL84" / "L1.json"

    def test_type_ref_uses_configured_relative_path(self, stores: Path) -> None:
        _write_app_json(stores, {"health_refs_dir": "custom_refs"})

        path = health_refs.save_type_ref(
            "EL84", "nos_a", {"id": "nos_a", "reference": {"ia": 48.0}})

        assert path == stores / "custom_refs" / "type" / "EL84" / "nos_a.json"
        assert not (stores / "config" / "health_refs").exists()
        # Reads follow writes — the whole module shares one root.
        assert [r["id"] for r in health_refs.list_type_refs("EL84")] == ["nos_a"]

    def test_type_ref_uses_absolute_path(self, stores: Path) -> None:
        external = stores / "external_refs"
        _write_app_json(stores, {"health_refs_dir": str(external)})

        health_refs.save_type_ref("EL84", "nos_a", {"id": "nos_a"})

        assert (external / "type" / "EL84" / "nos_a.json").is_file()
        assert health_refs.load_type_ref("EL84", "nos_a") == {"id": "nos_a"}

    def test_personal_baseline_uses_configured_relative_path(self, stores: Path) -> None:
        _write_app_json(stores, {"health_refs_dir": "custom_refs"})

        path = health_refs.save_personal_baseline(
            "EL84", "L1", {"lamp_id": "L1", "reference": {"ia": 45.0}})

        assert path == stores / "custom_refs" / "personal" / "EL84" / "L1.json"
        assert not (stores / "config" / "health_refs").exists()
        loaded = health_refs.load_personal_baseline("EL84", "L1")
        assert loaded is not None and loaded["reference"]["ia"] == 45.0

    def test_personal_baseline_uses_absolute_path(self, stores: Path) -> None:
        external = stores / "external_refs"
        _write_app_json(stores, {"health_refs_dir": str(external)})

        health_refs.save_personal_baseline("EL84", "L1", {"lamp_id": "L1"})

        assert (external / "personal" / "EL84" / "L1.json").is_file()

    def test_resolve_reference_reads_configured_root(self, stores: Path) -> None:
        """The scoring base itself must come from the configured root.

        Pinned separately from the save helpers: resolution walks its own
        lookup chain, and a relocated root that resolution cannot see would
        silently fall back to the datasheet — a shifted health-score base
        rather than a visible failure.
        """
        _write_app_json(stores, {"health_refs_dir": "custom_refs"})
        health_refs.save_type_ref(
            "EL84", "nos_a",
            {"id": "nos_a", "active": True, "reference": {"ia": 48.0, "s": 11.0}})

        ref = health_refs.resolve_reference(
            "type", "EL84", "L1", None, _make_lamp())

        assert ref["id"] == "nos_a"
        assert ref["reference"]["ia"] == 48.0
        assert ref["reference"]["s"] == 11.0

    def test_defaults_preserved_when_keys_absent(self, stores: Path) -> None:
        # No app.json at all
        path = health_measurements.save_health_measurement(
            "EL84",
            "L1",
            {
                "timestamp": "2026-05-12T10:00:00",
                "tube_type": "EL84",
                "lamp_id": "L1",
                "name": "h-default",
                "health": {"index": 80.0},
            },
        )
        assert (stores / "health_measurements" / "EL84").exists()
        assert "health_measurements" in str(path)


class TestTheDatasheetFolder:
    """The reference window looked for the datasheets next to the program and
    nowhere else: the folder was written into its code."""

    SHIPPED = "external_sources/lamp_datasheets"

    @pytest.mark.parametrize("configured, where", [
        (None, SHIPPED), ("", SHIPPED), ("shared/sheets", "shared/sheets")])
    def test_the_configuration_says_where(self, tmp_path: Path, monkeypatch,
                                          configured, where: str) -> None:
        monkeypatch.setattr(tube_reference, "_root", lambda: tmp_path)
        _write_app_json(tmp_path, {} if configured is None else {"datasheets_dir": configured})
        assert tube_reference.datasheet_folder() == (tmp_path / where).resolve()

    def test_a_folder_of_another_place(self, tmp_path: Path, monkeypatch) -> None:
        shared = tmp_path / "shared by projects"
        shared.mkdir()
        app = tmp_path / "app"
        monkeypatch.setattr(tube_reference, "_root", lambda: app)
        _write_app_json(app, {"datasheets_dir": str(shared)})
        assert tube_reference.datasheet_folder() == shared.resolve()

    def test_the_window_takes_it(self, tmp_path: Path, monkeypatch) -> None:
        from app.tube_browser import empty_reference_data, load_reference_data
        monkeypatch.setattr(tube_reference, "_root", lambda: tmp_path)
        _write_app_json(tmp_path, {"datasheets_dir": "shared/sheets"})
        wanted = (tmp_path / "shared/sheets").resolve()
        assert empty_reference_data().datasheets == wanted
        assert load_reference_data([]).datasheets == wanted

    def test_one_that_is_not_there_is_told_once_and_not_made(
            self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        data_paths._reset_warning_cache()
        _write_app_json(tmp_path, {"datasheets_dir": "mistyped"})
        with caplog.at_level(logging.WARNING, logger="lm19.data_paths"):
            for _ in range(2):
                data_paths.datasheets_root(tmp_path)
            assert len(caplog.records) == 1 and "mistyped" in caplog.text
            assert "datasheets_dir" in caplog.text and not (tmp_path / "mistyped").exists()
            (tmp_path / "there").mkdir()
            _write_app_json(tmp_path, {"datasheets_dir": "there"})
            data_paths.datasheets_root(tmp_path)
            assert len(caplog.records) == 1

    def test_the_shipped_configuration_names_every_folder(self) -> None:
        """What can be moved is seen in the file, not only in the code."""
        program = Path(data_paths.__file__).resolve().parents[1]
        shipped = json.loads((program / "config" / "app.json").read_text(encoding="utf-8"))
        defaults = _folders_of_the_program()
        assert len(defaults) == 4
        assert {key: shipped.get(key) for key in defaults} == defaults


_OWNER = "lm19/data_paths.py"


def _folders_of_the_program() -> dict:
    """The key of each configurable folder and its default: the folders the
    program writes to, and what else the owner of the paths asks for."""
    return {**data_paths.DATA_DIRS, **{
        node.args[1].value: node.args[2].value for node in ast.walk(_source_cache.tree(_OWNER))
        if isinstance(node, ast.Call) and len(node.args) == 3
        and all(isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                for arg in node.args[1:])}}


def _folders_put_together(source: str | ast.Module, folders: Set[str]) -> List[str]:
    """The literals of a module that name one of *folders* in a path."""
    parts: List[ast.expr] = []
    for node in ast.walk(ast.parse(source) if isinstance(source, str) else source):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            parts += [node.left, node.right]
        elif isinstance(node, ast.Call):
            called = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(
                node.func, "id", "")
            if called in ("Path", "joinpath", "join"):
                parts += node.args
    return [part.value for part in parts if isinstance(part, ast.Constant)
            and isinstance(part.value, str) and folders & set(Path(part.value).parts)]


class TestNoFolderIsPutTogetherElsewhere:
    """A path written where it is read cannot be moved by the configuration."""

    @staticmethod
    def _folders() -> Set[str]:
        named = {part for default in _folders_of_the_program().values()
                 for part in Path(default).parts}
        return named - {"config"}           # the files of the program itself

    @pytest.mark.parametrize("source, found", [
        ('root / "external_sources" / "lamp_datasheets"', 2),
        ('Path("external_sources/lamp_datasheets")', 1),
        ('root.joinpath("measurements", tube)', 1),
        ('os.path.join(root, "health_refs")', 1),
        ('root / "config" / "app.json"', 0),
        ('log.info("measurements")', 0)])
    def test_the_detector(self, source: str, found: int) -> None:
        assert len(_folders_put_together(source, self._folders())) == found

    def test_in_the_program(self) -> None:
        folders = self._folders()
        assert folders >= {"measurements", "health_refs", "lamp_datasheets"}
        told = {rel: hits for rel in _source_cache.files("app", "lm19") if rel != _OWNER
                and (hits := _folders_put_together(_source_cache.tree(rel), folders))}
        assert told == {}, "put the path together in lm19/data_paths.py"
