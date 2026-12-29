"""Start tests only where the computer has room for them.

    py tools/run_checked.py tests/test_x.py tests/test_y.py [-k EXPR] [--wait 30]
    py tools/run_checked.py @list_of_files.txt --log tmp/run.txt
    py tools/run_checked.py --ltspice tests/test_ltspice_roundtrip.py

Runs side by side slow one another, fail by their time limits and leave nothing
of the computer to whoever works at it - and a run started by hand sees nothing
of the others. This one looks first, at the load and at the runs under way
(whoever has started them), and is not started where there are too many:
exit code 3, with the reason. ``--wait`` - look again until there is room, for
so many minutes at most. Tests that start LTspice are left out: it takes five
processors to itself. ``--ltspice`` runs those alone, and beside nothing else.

The tests run below normal priority, on one process unless ``--workers`` says
otherwise. The exit code is that of pytest.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]

from low_priority import below_normal                 # noqa: E402
from tests._ltspice_guard import LTSPICE_MARK          # noqa: E402

# ── module local constants ──
NO_ROOM = 3                     # exit code: nothing was started
_LTSPICE = "ltspice"
# A process that takes less than this share of a processor waits for something.
_AT_WORK = 0.05
_LOOK_S = 6                     # how long the computer is looked at
_LOOK_AGAIN_S = 30.0


class Room(NamedTuple):
    """What may be under way beside a run: runs, and the load they make, %."""

    runs: int
    load_pct: float


_BESIDE_TESTS, _BESIDE_LTSPICE = Room(3, 70.0), Room(0, 25.0)

# The processor time of every Python and LTspice twice, and the load between.
_LOOK = r"""
$names = 'python', 'LTspice'; $before = @{}; $load = 0; $began = Get-Date
Get-Process $names -ErrorAction SilentlyContinue | ForEach-Object { $before[$_.Id] = $_.TotalProcessorTime.TotalSeconds }
for ($i = 0; $i -lt %(seconds)d; $i++) { Start-Sleep -Seconds 1
  $load += (Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'").PercentProcessorTime }
$span = ((Get-Date) - $began).TotalSeconds
$at = @(Get-Process $names -ErrorAction SilentlyContinue | Where-Object { $before.ContainsKey($_.Id) } | ForEach-Object {
  @{ id = $_.Id; name = $_.ProcessName; cores = ($_.TotalProcessorTime.TotalSeconds - $before[$_.Id]) / $span } })
@{ load = $load / %(seconds)d; at = $at } | ConvertTo-Json -Depth 3 -Compress
"""


def look() -> Dict:
    """The load of the computer (``load``, %) and the runs at work (``at``)."""
    said = subprocess.run(
        ["powershell", "-NoProfile", "-Command", _LOOK % {"seconds": _LOOK_S}],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=True).stdout
    told = json.loads(said[said.index("{"):])
    return {"load": told["load"], "at": [one for one in told["at"] if one["cores"] >= _AT_WORK]}


def why_not(there: Dict, room: Room) -> str:
    """Why nothing is to be started beside what is there; empty - there is room."""
    at_work = there["at"]
    if any(one["name"].lower().startswith(_LTSPICE) for one in at_work):
        return "LTspice is at work"
    if len(at_work) > room.runs:
        told = ", ".join(f"{one['id']} on {one['cores']:.1f}" for one in at_work)
        return f"{len(at_work)} runs at work, {room.runs} may be ({told})"
    if there["load"] > room.load_pct:
        return f"the computer is at {there['load']:.0f} %, over {room.load_pct:.0f}"
    return ""


def _files_of(named: Sequence[str]) -> List[str]:
    """The files named; ``@name`` - those listed in a file."""
    return [file for one in named for file in (
        Path(one[1:]).read_text(encoding="utf-8").split() if one.startswith("@") else [one])]


def _asked(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+")
    parser.add_argument("-k", default="", metavar="EXPR")
    parser.add_argument("--ltspice", action="store_true")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--wait", type=float, default=0.0, metavar="MINUTES")
    parser.add_argument("--log", type=Path)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    asked = _asked(argv)
    until = time.monotonic() + 60.0 * asked.wait
    while reason := why_not(look(), _BESIDE_LTSPICE if asked.ltspice else _BESIDE_TESTS):
        if time.monotonic() >= until:
            print(f"Not started: {reason}")
            return NO_ROOM
        print(f"{time.strftime('%H:%M:%S')} waiting: {reason}", flush=True)
        time.sleep(_LOOK_AGAIN_S)
    command = [sys.executable, "-m", "pytest", *_files_of(asked.files), "-q", "-n", str(asked.workers),
               "-m", LTSPICE_MARK if asked.ltspice else f"not {LTSPICE_MARK}"]
    if asked.k:
        command += ["-k", asked.k]
    if asked.log is None:
        return subprocess.run(command, cwd=ROOT, **below_normal()).returncode
    with asked.log.open("w", encoding="utf-8") as log:
        code = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, **below_normal()).returncode
    lines = asked.log.read_text(encoding="utf-8", errors="replace").splitlines()
    print(*[line for line in lines if line.startswith(("FAILED", "ERROR"))], lines[-1] if lines else "", sep="\n")
    return code


if __name__ == "__main__":
    sys.exit(main())
