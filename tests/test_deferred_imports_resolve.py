"""Every name the program imports from its own modules exists.

An import at the top of a module fails when the program starts. One
written inside a function fails when that function runs — at the click
of a menu item nobody has clicked since the name was renamed: the slot
raises, and the user gets neither the result nor a message. Here every
``from <own module> import <name>`` of the program, wherever it stands,
is resolved against the module it names.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
# the packages of the program, and its one top-level module
OWN_PACKAGES = ("app", "lm19")
OWN_MODULES = ("i18n_setup",)


def _own(module: str) -> bool:
    return (module in OWN_MODULES
            or module.split(".")[0] in OWN_PACKAGES)


def _module_name(path: Path) -> str:
    parts = list(path.relative_to(ROOT).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _absolute(node: ast.ImportFrom, importer: str, is_package: bool) -> str:
    """The module an import statement names, relative ones resolved."""
    if not node.level:
        return node.module or ""
    base = importer.split(".")
    # a package is its own first level; a module starts at its package
    base = base[:len(base) - node.level + (1 if is_package else 0)]
    return ".".join(base + ([node.module] if node.module else []))


def _unimportable(modules: Iterable[str]) -> List[str]:
    """The own modules among ``modules`` that do not import."""
    missing = []
    for module in modules:
        if not _own(module):
            continue
        try:
            importlib.import_module(module)
        except ImportError:
            missing.append(module)
    return missing


def unresolved_imports(source: str, importer: str,
                       is_package: bool = False) -> List[str]:
    """``module.name`` for every own import of ``source`` that names
    something its module does not have."""
    missing: List[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            # ``import lm19.tube_sim`` inside a function fails as late
            missing.extend(_unimportable(alias.name for alias in node.names))
            continue
        if not isinstance(node, ast.ImportFrom):
            continue
        module = _absolute(node, importer, is_package)
        if not _own(module):
            continue
        try:
            target = importlib.import_module(module)
        except ImportError:
            missing.append(module)
            continue
        for alias in node.names:
            if alias.name == "*" or hasattr(target, alias.name):
                continue
            try:
                # ``from package import submodule``
                importlib.import_module(f"{module}.{alias.name}")
            except ImportError:
                missing.append(f"{module}.{alias.name}")
    return missing


def unresolved_of(sources: Iterable[Tuple[Path, str]],
                  ) -> Dict[str, List[str]]:
    """Module -> what it imports in vain, for the modules that do."""
    missing: Dict[str, List[str]] = {}
    for path, module in sources:
        unresolved = unresolved_imports(
            path.read_text(encoding="utf-8"), module,
            is_package=path.name == "__init__.py")
        if unresolved:
            missing[module] = unresolved
    return missing


def _sources() -> Iterator[Tuple[Path, str]]:
    for package in OWN_PACKAGES:
        for path in sorted((ROOT / package).rglob("*.py")):
            yield path, _module_name(path)
    for module in OWN_MODULES:
        yield ROOT / f"{module}.py", module


class TestTheGuardItself:

    def test_a_name_that_is_not_there_is_found_inside_a_function(
        self,
    ) -> None:
        source = ("def export() -> None:\n"
                  "    from lm19.io_utils import no_such_writer\n")
        assert unresolved_imports(source, "app.some_tab") == [
            "lm19.io_utils.no_such_writer"]

    def test_a_module_that_is_not_there_is_found(self) -> None:
        source = "def f() -> None:\n    from lm19.no_such_module import x\n"
        assert unresolved_imports(source, "app.some_tab") == [
            "lm19.no_such_module"]

    def test_a_name_that_is_there_passes(self) -> None:
        source = ("def f() -> None:\n"
                  "    from lm19.io_utils import write_json\n"
                  "    from lm19 import io_utils\n"
                  "    from i18n_setup import t\n")
        assert unresolved_imports(source, "app.some_tab") == []

    def test_a_relative_import_is_resolved(self) -> None:
        good = "from .io_utils import write_json\n"
        bad = "from .io_utils import no_such_writer\n"
        up = "from ..io_utils import no_such_writer\n"
        assert unresolved_imports(good, "lm19.some_module") == []
        assert unresolved_imports(bad, "lm19.some_module") == [
            "lm19.io_utils.no_such_writer"]
        assert unresolved_imports(bad, "lm19", is_package=True) == [
            "lm19.io_utils.no_such_writer"]
        assert unresolved_imports(up, "lm19.scan.runner") == [
            "lm19.io_utils.no_such_writer"]

    def test_a_plain_import_inside_a_function_is_resolved(self) -> None:
        good = "def f() -> None:\n    import lm19.io_utils\n    import i18n_setup\n"
        bad = "def f() -> None:\n    import lm19.no_such_module, os\n"
        assert unresolved_imports(good, "lm19.model_compare") == []
        assert unresolved_imports(bad, "lm19.model_compare") == ["lm19.no_such_module"]

    def test_the_modules_of_others_are_not_judged(self) -> None:
        source = "from os.path import no_such_function\n"
        assert unresolved_imports(source, "app.some_tab") == []

    def test_the_files_walked_are_told_apart(self, tmp_path: Path) -> None:
        """Only the file that imports in vain is named, and the file of a
        package is read as one: its relative import starts at itself."""
        good = tmp_path / "good.py"
        bad = tmp_path / "bad.py"
        package = tmp_path / "__init__.py"
        good.write_bytes(b"from lm19.io_utils import write_json\n")
        bad.write_bytes(b"def f() -> None:\n"
                        b"    from lm19.io_utils import no_such_writer\n")
        package.write_bytes(b"from .io_utils import no_such_reader\n")
        assert unresolved_of([(good, "app.good"), (bad, "app.bad"),
                              (package, "lm19")]) == {
            "app.bad": ["lm19.io_utils.no_such_writer"],
            "lm19": ["lm19.io_utils.no_such_reader"]}

    def test_the_program_is_walked(self) -> None:
        names = {name for _, name in _sources()}
        assert {"app.compare_tab", "lm19.scan.runner", "lm19",
                "i18n_setup"} <= names


def test_every_own_import_resolves() -> None:
    """One test over every module of the program: a failure names each
    module and the names it imports in vain."""
    missing = unresolved_of(_sources())
    assert not missing, (
        "modules that import what their own modules do not have: "
        + "; ".join(f"{module}: {names}"
                    for module, names in sorted(missing.items())))
