"""Run a command below normal priority, so a run leaves the machine
responsive.

    py tools/low_priority.py py -m pytest tests/ -q
    py tools/low_priority.py py tools/mutation_audit.py spec.py

The command is created below normal. On Windows a process created below
normal passes its class on to the processes it starts, so the workers of
a test run and the simulators they launch follow. The exit code is that
of the command.
"""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Any, Dict

# ── module local constants ──
_NICE_STEP = 10             # the same intent where priorities are "nice"


def _lower_nice() -> None:
    os.nice(_NICE_STEP)


def below_normal() -> Dict[str, Any]:
    """Keyword arguments that make ``subprocess`` start a command below
    normal priority.

    The class is given at creation: no call is left whose failure could
    go unnoticed and leave the run at normal priority.
    """
    if os.name == "nt":
        return {"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS}
    return {"preexec_fn": _lower_nice}


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    return subprocess.call(sys.argv[1:], **below_normal())


if __name__ == "__main__":
    sys.exit(main())
