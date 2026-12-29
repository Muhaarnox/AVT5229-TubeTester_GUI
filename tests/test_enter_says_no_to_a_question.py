"""A question of the program is not let through by Enter.

A box that comes up under a key being pressed is answered by its default button:
with "Yes" there a run went on a cold tube, or past the card of its tube. The
default is "No", and nothing is done - unless it is "No" that throws something
away. The library takes "Yes" where it is not told.
"""
from __future__ import annotations

import ast
from collections import Counter
from typing import List, Optional

import pytest

from tests import _source_cache

# "Yes" keeps what a scan that has failed did measure, reads in the measurements
# of the file chosen, writes down the look of the plots that was asked for.
YES_LOSES_NOTHING = {"app/import_controller.py": 2, "app/main_window_builders.py": 1, "app/main_window_scan.py": 1}


def _questions(module: ast.AST) -> List[ast.Call]:
    return [node for node in ast.walk(module)
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "QMessageBox.question"]


def _said_by_enter(question: ast.Call) -> Optional[str]:
    """The name of its default button; ``None`` - the program does not say one."""
    given = question.args[4] if len(question.args) > 4 else next(
        (more.value for more in question.keywords if more.arg == "defaultButton"), None)
    return None if given is None else ast.unparse(given).rsplit(".", 1)[-1].lower()


@pytest.mark.timeout(_source_cache.SCAN_TIMEOUT_S)
def test_of_the_whole_window() -> None:
    answers = [(path, _said_by_enter(question)) for path in _source_cache.files("app")
               for question in _questions(_source_cache.tree(path))]
    assert len(answers) > sum(YES_LOSES_NOTHING.values()) + 10, "the walk has lost its way"
    assert [path for path, said in answers if said is None] == []
    assert Counter(path for path, said in answers if said != "no") == YES_LOSES_NOTHING


@pytest.mark.parametrize("more, said", [
    ("", None), (", QMessageBox.Yes | QMessageBox.No", None),
    (", QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes", "yes"),
    (", QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No", "no"),
    (", yes | no, no", "no"), (", defaultButton=QMessageBox.Yes", "yes")])
def test_the_guard_reads_every_way_to_say_it(more: str, said: Optional[str]) -> None:
    (question,) = _questions(ast.parse(f"QMessageBox.question(self, title, text{more})"))
    assert _said_by_enter(question) == said
