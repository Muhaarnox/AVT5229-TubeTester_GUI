"""A stored record that cannot be read is skipped and named.

Every reader of the stores -- the measurements, the records of Health, the
references of Health, the comparison of models over the store, the scans
laid over a model -- takes a file through ``lm19.io_utils.read_record``. A
file that cannot be read, is not UTF-8 text, is not JSON, or is JSON of
something other than an object is left out with a WARNING that names it,
and the records next to it are read as ever: one broken file neither takes
the listing down nor vanishes from it without a word.
"""
from __future__ import annotations

import ast
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import pytest

from lm19 import health_measurements, health_refs, measurements, model_compare
from lm19.io_utils import RecordUnreadable, read_record
from lm19.tube_reference import ScanFile
from lm19.tube_reference_overlay import read_scan

_LM19 = Path(__file__).resolve().parents[1] / "lm19"
# The modules of lm19 that read configuration rather than records: each
# has its own rule for a file that is missing or bad.
_CONFIG_READERS = frozenset({"tube_catalog.py", "tube_params.py"})
TUBE = "EL84"
LAMP = "L1"
STAMP = "2026-12-01T10:00:00"
BROKEN = "broken.json"

# what a broken file can hold
KINDS: Dict[str, bytes] = {
    "a list": b"[250.0, -7.3, 48.0]\n",
    "not UTF-8": b'{"name": "\xff"}\n',
    "not JSON": b'{"name": \n',
}
# a point of an EL84 at its operating point
POINT = {"ua": 250.0, "ug1": -7.3, "ia": 48.0, "ug2": 250.0, "ig2": 5.0}


@pytest.fixture
def stores(stores: Path) -> Path:
    """The stores in a folder of the test."""
    return stores


def _a_measurement(name: str = "good") -> Path:
    return measurements.save_measurement(TUBE, LAMP, {
        "timestamp": STAMP, "tube_type": TUBE, "lamp_id": LAMP, "name": name,
        "points": [dict(POINT, ua=ua) for ua in (150.0, 200.0, 250.0)]})


def _a_health_record() -> Path:
    return health_measurements.save_health_measurement(TUBE, LAMP, {
        "timestamp": STAMP, "tube_type": TUBE, "lamp_id": LAMP, "name": "good"})


def _beside(saved: Path, content: bytes, name: str = BROKEN) -> Path:
    broken = saved.with_name(name)
    broken.write_bytes(content)
    return broken


def _entries_of_the_store(content: bytes) -> Tuple[Path, Any]:
    broken = _beside(_a_measurement(), content)
    return broken, [e["name"] for e in measurements.list_measurement_entries()]


def _health_entries(content: bytes) -> Tuple[Path, Any]:
    broken = _beside(_a_health_record(), content)
    return broken, [r["name"] for r in health_measurements.list_health_entries(TUBE)]


def _type_references(content: bytes) -> Tuple[Path, Any]:
    broken = _beside(health_refs.save_type_ref(TUBE, "R1", {"timestamp": STAMP}), content)
    return broken, [Path(r["_path"]).stem for r in health_refs.list_type_refs(TUBE)]


def _the_active_reference(content: bytes) -> Tuple[Path, Any]:
    """The broken file is neither taken nor written over."""
    broken = _beside(health_refs.save_type_ref(TUBE, "R1", {"timestamp": STAMP}), content)
    health_refs.set_active_type_ref(TUBE, "R1")
    return broken, (health_refs.load_type_ref(TUBE, "R1")["active"],
                    broken.read_bytes() == content)


def _one_type_reference(content: bytes) -> Tuple[Path, Any]:
    saved = health_refs.save_type_ref(TUBE, "R1", {"timestamp": STAMP})
    saved.write_bytes(content)
    return saved, health_refs.load_type_ref(TUBE, "R1")


def _a_personal_baseline(content: bytes) -> Tuple[Path, Any]:
    saved = health_refs.save_personal_baseline(TUBE, LAMP, {"timestamp": STAMP})
    saved.write_bytes(content)
    return saved, health_refs.load_personal_baseline(TUBE, LAMP)


def _models_over_the_store(content: bytes) -> Tuple[Path, Any]:
    saved = _a_measurement()
    broken = _beside(saved, content)
    rows = model_compare.compare_all_files(str(saved.parents[1]))
    return broken, [row.file_name for row in rows]


def _a_scan_laid_over(content: bytes) -> Tuple[Path, Any]:
    broken = _beside(_a_measurement(), content)
    scan = read_scan(ScanFile(broken, LAMP, STAMP, "broken"), card_ug2=250.0)
    return broken, (bool(scan.problem), scan.points)


READERS: Dict[str, Tuple[Callable[[bytes], Tuple[Path, Any]], Any]] = {
    "the entries of the store": (_entries_of_the_store, ["good"]),
    "the history of Health": (_health_entries, ["good"]),
    "the references of a type": (_type_references, ["R1"]),
    "the active reference": (_the_active_reference, (True, True)),
    "one reference": (_one_type_reference, None),
    "a personal baseline": (_a_personal_baseline, None),
    "the models over the store": (_models_over_the_store, []),
    "a scan laid over a model": (_a_scan_laid_over, (True, ())),
}


@pytest.mark.parametrize("kind", sorted(KINDS))
@pytest.mark.parametrize("reader", sorted(READERS))
def test_a_broken_record_is_left_out_and_named(
        stores: Path, caplog: pytest.LogCaptureFixture, reader: str, kind: str) -> None:
    read, expected = READERS[reader]
    with caplog.at_level(logging.WARNING):
        broken, got = read(KINDS[kind])
    assert got == expected
    assert [record for record in caplog.records
            if record.levelno >= logging.WARNING and broken.name in record.getMessage()]


class TestTheReader:

    def test_an_object_is_given_as_it_is(self, tmp_path: Path) -> None:
        path = tmp_path / "good.json"
        path.write_bytes(b'{"lamp_id": "L1", "points": []}\n')
        assert read_record(path) == {"lamp_id": "L1", "points": []}

    @pytest.mark.parametrize("kind, why", [
        ("a list", "list"), ("not UTF-8", "utf-8"), ("not JSON", "Expecting value")])
    def test_what_it_cannot_take_it_says_why(self, tmp_path: Path, kind: str,
                                             why: str) -> None:
        path = tmp_path / BROKEN
        path.write_bytes(KINDS[kind])
        with pytest.raises(RecordUnreadable, match=why):
            read_record(path)

    def test_a_file_that_is_not_there(self, tmp_path: Path) -> None:
        with pytest.raises(RecordUnreadable):
            read_record(tmp_path / "gone.json")


def _readers_of_json(tree: ast.Module) -> List[int]:
    return [node.lineno for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("load", "loads")
            and isinstance(node.func.value, ast.Name) and node.func.value.id == "json"]


def test_records_are_read_by_the_one_reader() -> None:
    """A module of lm19 that reads JSON is either a reader of configuration,
    named here, or reads through ``read_record``."""
    reading = {}
    for path in sorted(_LM19.rglob("*.py")):
        if path.name in _CONFIG_READERS or path.name == "io_utils.py":
            continue
        lines = _readers_of_json(ast.parse(path.read_text(encoding="utf-8")))
        if lines:
            reading[str(path.relative_to(_LM19))] = lines
    assert reading == {}


def test_the_readers_of_configuration_are_still_readers() -> None:
    """A name in the list that no longer reads JSON is taken out of it."""
    assert sorted(name for name in _CONFIG_READERS
                  if not _readers_of_json(ast.parse(
                      (_LM19 / name).read_text(encoding="utf-8")))) == []
