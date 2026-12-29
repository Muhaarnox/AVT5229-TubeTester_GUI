"""The computing core imports no GUI.

``lm19/`` is the logic of the application — scanning, models, the
amplifier analysis, the optimizer; ``app/`` is the interface built on
it. The core has to stay usable without a display: from scripts, from
bench tools, from tests that run no event loop. One import of the GUI
toolkit or of the plotting library anywhere in it ends that — and so
does one of the interface of the program itself, which brings the
toolkit with it and turns the layering upside down.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import List

import pytest

pytestmark = [pytest.mark.smoke_analysis]

LOGIC = Path(__file__).resolve().parents[1] / "lm19"
GUI_PACKAGES = frozenset({"PySide6", "PySide2", "PyQt5", "PyQt6",
                          "pyqtgraph", "shiboken6"})
# the interface of the program, built on the core
INTERFACE_PACKAGE = "app"


def _gui_imports(source: str) -> List[str]:
    """``line: module`` for every import of a GUI package in ``source``,
    wherever it stands (a function body and a typing-only block
    included)."""
    found: List[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            modules = [node.module]
        else:
            # a relative import stays inside the core
            continue
        found.extend(f"{node.lineno}: {module}" for module in modules
                     if module.split(".")[0] in GUI_PACKAGES | {INTERFACE_PACKAGE})
    return found


class TestTheGuardItself:

    @pytest.mark.parametrize("source", [
        "import PySide6",
        "import PySide6.QtCore as core",
        "from PySide6.QtWidgets import QWidget",
        "import pyqtgraph as pg",
        "from pyqtgraph import PlotWidget",
        "def late():\n    from PySide6 import QtGui\n",
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n"
        "    from PySide6.QtCore import QObject\n",
        "import numpy, pyqtgraph",
        "from app.ui_theme import COLOR_RED",
        "import app.main_window",
        "def late():\n    from app import plot_manager\n",
    ])
    def test_an_import_of_the_gui_is_seen(self, source: str) -> None:
        assert len(_gui_imports(source)) == 1

    @pytest.mark.parametrize("source", [
        "import numpy as np",
        "from lm19.constants import SOURCE_MEASUREMENTS",
        "text = 'import PySide6'",
        "# from pyqtgraph import PlotWidget",
        "from . import pyqtgraph_like",
        "from lm19.app_config import AppConfig",
        "from .app_config import AppConfig",
        "import application_notes",
    ])
    def test_what_only_looks_like_one_is_not(self, source: str) -> None:
        assert _gui_imports(source) == []


class TestTheLogicPackage:

    def test_it_is_there_to_be_checked(self) -> None:
        files = list(LOGIC.rglob("*.py"))
        assert len(files) > 40
        assert (LOGIC / "amp_engine.py") in files
        assert any(path.parent.name == "amplifier" for path in files)

    def test_no_file_of_it_imports_the_gui(self) -> None:
        offenders = [
            f"{path.relative_to(LOGIC.parent).as_posix()}:{hit}"
            for path in sorted(LOGIC.rglob("*.py"))
            for hit in _gui_imports(path.read_text(encoding="utf-8"))]
        assert not offenders, (
            "the logic package must not import the GUI:\n  "
            + "\n  ".join(offenders))
