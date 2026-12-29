"""The whole suite in two steps: everything that runs in parallel, then
the tests that start LTspice, one at a time.

    py tools/run_suite.py [pytest options]

LTspice solves on as many threads as the machine has logical processors,
and they wait for one another actively: beside any busy process of the
same priority a run that takes seconds alone stalls for minutes. A
parallel run therefore leaves those tests out (tests/_ltspice_guard.py),
and the second step runs them with nothing else beside them. Both steps
run below normal priority; options given here go to both, the second
step keeps its own selection and runs on one process. The exit code is
the first non-zero one.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]

from low_priority import below_normal                 # noqa: E402
from tests._ltspice_guard import LTSPICE_MARK          # noqa: E402

# ── module local constants ──
TESTS = "tests"
PARALLEL_STEP = "parallel step"
LTSPICE_STEP = "LTspice step"
_ONE_PROCESS = ("-n", "0")


def steps(options: Sequence[str]) -> List[Tuple[str, List[str]]]:
    """The two pytest commands, in the order they run."""
    pytest = [sys.executable, "-m", "pytest", TESTS, *options]
    return [(PARALLEL_STEP, pytest),
            (LTSPICE_STEP, pytest + ["-m", LTSPICE_MARK, *_ONE_PROCESS])]


def main(argv: Optional[Sequence[str]] = None) -> int:
    options = list(sys.argv[1:] if argv is None else argv)
    planned = steps(options)
    codes: List[int] = []
    for title, command in planned:
        print(f"=== run_suite: {title}: {' '.join(command[2:])}", flush=True)
        codes.append(subprocess.call(command, cwd=ROOT, **below_normal()))
    print("=== run_suite: " + ", ".join(
        f"{title} exit {code}" for (title, _), code in zip(planned, codes)),
        flush=True)
    return next((code for code in codes if code != 0), 0)


if __name__ == "__main__":
    sys.exit(main())
