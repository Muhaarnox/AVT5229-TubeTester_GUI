"""The sources of the program and their parse trees, read once per process.

The guards of conventions walk the whole tree many times over, a guard per
rule and a case per parameter; reading and parsing every file once keeps them
quick. A tree is shared between the guards: none of them may change it.
"""

from __future__ import annotations

import ast
from functools import lru_cache
from pathlib import Path
from typing import Tuple

PROGRAM = Path(__file__).resolve().parents[1]
# What a check that goes over the sources of the program and of its tests may
# take, in seconds: the first of a process parses them all - seconds each on an
# idle machine, several times that beside the other workers of a parallel run.
SCAN_TIMEOUT_S = 60


@lru_cache(maxsize=None)
def files(*folders: str) -> Tuple[str, ...]:
    """The Python files of *folders*, as paths from the program folder."""
    return tuple(sorted(path.relative_to(PROGRAM).as_posix()
                        for folder in folders
                        for path in (PROGRAM / folder).rglob("*.py")))


@lru_cache(maxsize=None)
def source(rel: str) -> str:
    return (PROGRAM / rel).read_text(encoding="utf-8")


@lru_cache(maxsize=None)
def tree(rel: str) -> ast.Module:
    return ast.parse(source(rel), filename=rel)


def trees_kept() -> int:
    """How many parse trees this process keeps."""
    return tree.cache_info().currsize


def module_name(rel: str) -> str:
    """The dotted name a file of the program is imported by."""
    parts = list(Path(rel).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)
