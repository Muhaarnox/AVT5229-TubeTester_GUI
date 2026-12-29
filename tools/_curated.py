"""Tools that write over files kept by hand stop unless told otherwise.

The cards (config/lamps.json) and their limits (config/lamp_limits.json)
are made from the data sheets. A run that fetches the same fields from
somewhere else replaces them with what it finds — so it has to be asked
for twice.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

FORCE_FLAG = "--force-overwrite"
REFUSED_EXIT = 2


def add_force_flag(parser: argparse.ArgumentParser, lost: str) -> None:
    """The flag that lets a tool overwrite; ``lost`` — what it costs."""
    parser.add_argument(FORCE_FLAG, action="store_true",
                        help=f"required when the files exist: {lost}")


def refuse(files: Iterable[Path], why: str) -> int:
    """Say why the run stops, with the way to have it anyway; returns the
    exit code."""
    names = ", ".join(str(path) for path in files)
    print(f"REFUSED: {names} already there.\n{why}\n"
          f"Re-run with {FORCE_FLAG} if you really mean it.", file=sys.stderr)
    return REFUSED_EXIT
