"""The tube reference speaks its vocabularies through constants only.

Codes of electrodes, kinds, relations, signals, bases, drawing forms and
the rest cross module boundaries and are compared as strings; a typo in a
literal silently takes another branch. The registries in the owner
modules are the source of truth, and they are found, not listed
(``tests/_vocabulary.py``): every public upper-case name of a subsystem
module bound to a frozenset or a tuple of strings is a registry unless
``NOT_VOCABULARY`` says why not, so a registry added later is guarded from
its first line.

The guard of the whole tree (``test_conventions_guards.py::
TestContractVocabularies``) leaves short codes out: elsewhere "g2" is a
net of a netlist and "a" a key. In the files of the subsystem a code has
one meaning, so here every code of two characters or more is guarded, and
keys count too: a code is written only where its constant is defined.

Single-character codes ("a", "k", "s", sections "1"/"2") are left out even
here: they collide with the documented field names of a mode ("s" is the
transconductance) and with plain text, so a scan for them would cry wolf.
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, FrozenSet, List

from lm19.constants import TOPOLOGY_TRIODE_CONNECTED
from lm19.pinout_layout import FORM_PLATE
from lm19.tube_bases import BASE_NOVAL
from lm19.tube_catalog import (
    KIND_DUAL_TRIODE, LAYOUT_SECTIONS, MODE_FIELDS, RELATION_PIN_COMPATIBLE)
from tests import _source_cache, _vocabulary

APP = Path(__file__).resolve().parent.parent
MODULE_PATTERNS = ("lm19/tube_bases.py", "lm19/tube_catalog.py", "lm19/tube_search.py",
                   "lm19/tube_reference*.py", "lm19/pinout_*.py")
PATTERNS = MODULE_PATTERNS + (
    "app/tube_browser*.py", "app/tube_card*.py", "app/tube_picker*.py",
    "app/tube_compare*.py", "app/pinout_*.py", "app/reference_tab*.py",
    "tests/test_tube_bases.py", "tests/test_tube_catalog*.py",
    "tests/test_tube_search*.py", "tests/test_tube_reference*.py",
    "tests/test_tube_browser*.py", "tests/test_tube_card*.py",
    "tests/test_tube_picker*.py", "tests/test_tube_compare*.py",
    "tests/test_pinout_*.py", "tests/test_reference_tab*.py")
# string collections of the subsystem modules that are not its vocabulary
NOT_VOCABULARY = {
    "MODE_CONNECTIONS": "the project's topology codes, guarded with the "
                        "contract vocabularies of the whole project",
    "MODE_FIELDS": "documented value keys of a typical mode, like the keys of "
                   "a measured point",
    "TABLE_FIELDS": "the same value keys, in the order of the table columns",
}
MIN_CODE_LENGTH = 2


def _module_names() -> FrozenSet[str]:
    return frozenset(_source_cache.module_name(path.relative_to(APP).as_posix())
                     for pattern in MODULE_PATTERNS for path in APP.glob(pattern))


def registries() -> Dict[str, FrozenSet[str]]:
    """Every string collection the subsystem modules define, by name."""
    modules = _module_names()
    return {name.rsplit(".", 1)[1]: words
            for name, words in _vocabulary.registries().items()
            if name.rsplit(".", 1)[0] in modules}


def _vocabulary_of_the_subsystem() -> FrozenSet[str]:
    return frozenset(code for name, reg in registries().items()
                     if name not in NOT_VOCABULARY
                     for code in reg if len(code) >= MIN_CODE_LENGTH)


def _files() -> List[Path]:
    seen = set()
    for pattern in PATTERNS:
        for path in sorted(APP.glob(pattern)):
            if path.name != Path(__file__).name and path not in seen:
                seen.add(path)
    return sorted(seen)


def literal_violations(source: str, vocab: FrozenSet[str]) -> List[int]:
    """Line numbers of codes written outside their definitions and docstrings."""
    return [line for line, _code in
            _vocabulary.spelled_out(ast.parse(source), vocab, keys_are_uses=True)]


def test_the_subsystem_files_use_constants_for_their_codes():
    vocab = _vocabulary_of_the_subsystem()
    found = {}
    for path in _files():
        lines = literal_violations(path.read_text(encoding="utf-8"), vocab)
        if lines:
            found[path.relative_to(APP).as_posix()] = lines
    assert found == {}


def test_the_guard_sees_the_files_it_is_meant_to():
    names = {p.name for p in _files()}
    assert {"tube_catalog.py", "tube_reference.py", "pinout_layout.py",
            "pinout_view.py", "test_tube_catalog.py"} <= names


def test_registries_are_found_without_a_list():
    found = registries()
    assert {"ELECTRODES", "KINDS", "SIGNALS", "KNOWN_BASES", "FORMS",
            "LAYOUT_HINTS", "KIND_GROUPS", "PINOUT_VERDICTS"} <= set(found)
    assert not any(name.startswith("_") for name in found)


def test_every_exemption_names_a_collection_that_exists():
    assert set(NOT_VOCABULARY) <= set(registries())


def test_the_guard_flags_a_literal_and_spares_definitions_and_docs():
    vocab = _vocabulary_of_the_subsystem()
    sample = ('"""Docs may say pentode."""\nKIND_X = "dual_triode"\n'
              'ok = kind == "dual_triode"\nlabel = LABELS["dual_triode"]\n')
    assert literal_violations(sample, vocab) == [3, 4]


def test_short_codes_are_out_of_scope_and_long_ones_in():
    vocab = _vocabulary_of_the_subsystem()
    assert {KIND_DUAL_TRIODE, RELATION_PIN_COMPATIBLE, BASE_NOVAL, FORM_PLATE,
            LAYOUT_SECTIONS} <= vocab
    assert TOPOLOGY_TRIODE_CONNECTED not in vocab
    assert not set(MODE_FIELDS) & vocab
    assert not any(len(code) < MIN_CODE_LENGTH for code in vocab)
