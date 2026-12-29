"""One default to a setting, wherever it is asked for.

A setting has a value in the code, one in the file the program ships and one
in the reference of the configuration. Where they part, the tests try a
program nobody has: S/R/K held its corners to 2 V in every test and to 1 V in
the window, and refused a third of the tubes there.
"""
from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from typing import Dict, Iterator, Tuple, Type

import pytest

from lm19.app_config import AppConfig
from lm19.scan.settings import ScanSettings
from lm19.srk import SrkSettings

REFERENCE = Path(__file__).resolve().parents[1] / "docs" / "CONFIG_REFERENCE.md"
# the files that make one set of settings, and what their keys are called in it
PREFIXES = {"app.json": "", "scan.json": "scan_", "srk.json": "srk_", "health.json": "health_", "view.json": "view_"}
_FILE = re.compile(r"^## `config/(\S+)`")
_ROW = re.compile(r"^\| `(\w+)` \|[^|]*\| `([^`]*)` \|")

# The port the program last talked to is of one desk.
OF_THE_DESK = {"default_com_port"}
# Where the data is, and the stars of the tube reference: whoever needs them
# reads them out of the file (``lm19/data_paths.py``, ``lm19/tube_reference.py``).
READ_ELSEWHERE = {"measurements_dir", "health_measurements_dir", "health_refs_dir", "datasheets_dir", "view_favourite_tubes"}


def _documented() -> Iterator[Tuple[str, object]]:
    """The settings the reference names, by their names in the program."""
    file = None
    for line in REFERENCE.read_text(encoding="utf-8").splitlines():
        if heading := _FILE.match(line):
            file = heading.group(1)
        elif file in PREFIXES and (row := _ROW.match(line)):
            yield PREFIXES[file] + row.group(1), json.loads(row.group(2))


DOCUMENTED = dict(_documented())


def _defaults(of: Type) -> Dict[str, object]:
    return {field.name: field.default for field in dataclasses.fields(of) if field.default is not dataclasses.MISSING}


@pytest.mark.parametrize("name", sorted(DOCUMENTED.keys() - OF_THE_DESK - READ_ELSEWHERE))
def test_the_reference_names_the_default_of_the_program(name: str) -> None:
    assert getattr(AppConfig(), name) == DOCUMENTED[name]


def test_the_reference_names_every_setting() -> None:
    assert {field.name for field in dataclasses.fields(AppConfig)} | READ_ELSEWHERE == DOCUMENTED.keys()


@pytest.mark.parametrize("settings, prefix, apart", [
    # (a run that is not told of an allowance is held to the card itself)
    (ScanSettings, "scan_", {"pa_over_pct", "pig2_over_pct"}),
    # (the grid is swept when the window asks for it)
    (SrkSettings, "srk_", {"ug1_step"})])
def test_a_run_that_is_told_nothing_takes_the_same(settings: Type, prefix: str, apart: set) -> None:
    program = _defaults(AppConfig)
    own = {name: value for name, value in _defaults(settings).items() if prefix + name in program}
    assert len(own) >= 5
    assert {name for name, value in own.items() if value != program[prefix + name]} == apart
