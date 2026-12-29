"""Mutation audit: break the code on purpose and see whether a test notices.

A test suite that passes says nothing about what it would catch. This tool
answers the question the suite cannot: for each plausible mistake, does at
least one test fail? A mutation that survives is a hole — usually at a call
site, which is where this project's bugs live.

Usage::

    py tools/mutation_audit.py spec.py                 # run the whole table
    py tools/mutation_audit.py spec.py --only 3 7      # just those entries
    py tools/mutation_audit.py spec.py --list          # show the table
    py tools/mutation_audit.py spec.py --killers       # name every killer

A spec is a Python file with a ``MUTATIONS`` list of dicts::

    MUTATIONS = [
        {
            "name": "the anode selector is not passed on",
            "file": "lm19/simulator/device.py",
            "old": "anode=int(self._actual[CHANNEL_AN]),",
            "new": "anode=1,",
            "tests": ["tests/test_simulator_occupant.py"],
        },
    ]

``count`` may be given when the text appears more than once (all
occurrences are replaced, and a different number found is an error, not a
warning: a mutation that did not apply would look like a surviving one).

Before anything is mutated, every test selection of the run is run once on
the untouched tree and must pass: against a selection that already fails,
or that runs no test at all, every mutation would look killed. For the same
reason a selection that pytest could not run (no such test, nothing
collected, an internal error) makes the mutation SKIPPED, not KILLED.

A run stops a selection at its first failure: one failing test answers
the question. ``--killers`` runs every selection to the end instead and
names every test that fails under each mutation, then sorts the tests of
the selections into those that alone kill a mutation, those that kill only
what another test also kills, and those that killed nothing. That is a
statement about the table, not about the tests: a test guards whatever the
table does not mutate as well. Verdicts and the exit code are the same in
both kinds of run; the naming one costs the full length of every selection
for every mutation.

**Restoring never goes through version control.** The original bytes are
held in memory and written back, and the file is compared byte for byte
afterwards; a working copy holds other people's uncommitted work, and
``revert`` has no undo. Nothing else may run against the tree while this
is working: a mutation is live on disk for the length of one test run.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import runpy
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

if TYPE_CHECKING:
    from _pytest.terminal import TerminalReporter

# ── module local constants ──

# Verdicts. A skipped mutation counts as a failure of the audit, not as a
# neutral outcome: silence about whether it applied is the one thing an
# audit must never produce.
KILLED = "KILLED"
SURVIVED = "SURVIVED"
SKIPPED = "SKIPPED"

_PYTEST_ARGS = ("-q", "-n", "0", "--no-header")
_STOP_AT_FIRST_FAILURE = ("-x",)

# A run that names its tests starts this file again with this word first:
# pytest then runs with the module as a plugin (the hook at its end), which
# prints one line per test after the run -- the mark, how the test ended,
# its node id. pytest's own summary lines carry the message after the id
# and cannot be told from an id that holds the same separator.
_NAMING_RUN = "--pytest-naming-its-tests"
_NAME_MARK = "mutation-audit-test "
_ENDED_PASSED = "passed"
# How pytest's terminal reporter files the reports of a test that did not
# pass: a failure of the test itself, an error around it (fixture, teardown,
# collection).
_ENDED_BADLY = ("failed", "error")

# A mutation can turn a bounded wait into an endless one — removing the cost
# of a fruitless poll, say. That is a test selection that does not pass, so
# it counts as killed, but it must not hang the audit.
_TEST_TIMEOUT_S = 600.0

# pytest's exit codes ("Exit codes" in the pytest documentation): all tests
# passed, and the codes that say the selection did not run at all.
_PYTEST_PASSED = 0
_PYTEST_NOT_RUN = {
    3: "pytest stopped with an internal error",
    4: "pytest could not run the selection (a test that does not exist?)",
    5: "the selection collected no tests",
}


_FAILURE_PREFIXES = ("FAILED", "ERROR")
_NOTE_CHARS = 300

# A selection runs without writing bytecode. Python takes a cached module
# for current when the source has the same size and the same modification
# second; a mutation of the same length written within the second of the
# run before it would otherwise run that run's code -- the mutation before,
# or none at all.
_NO_BYTECODE = {"PYTHONDONTWRITEBYTECODE": "1"}


@dataclass
class SelectionRun:
    """How one run of a test selection ended."""
    passed: bool
    ran: bool = True
    note: str = ""
    # Node ids in pytest's order; filled only by a run that names its tests.
    failed_tests: Tuple[str, ...] = ()
    passed_tests: Tuple[str, ...] = ()


def _named_tests(output: str) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """(failed, passed) node ids printed by a run that names its tests.

    A test that passed and then broke in its teardown is reported both
    ways; it did not pass."""
    failed: Dict[str, None] = {}
    passed: Dict[str, None] = {}
    for line in output.splitlines():
        if not line.startswith(_NAME_MARK):
            continue
        ended, _, test = line[len(_NAME_MARK):].partition(" ")
        (passed if ended == _ENDED_PASSED else failed)[test] = None
    return (tuple(failed),
            tuple(test for test in passed if test not in failed))


def _what_failed(output: str) -> str:
    """The first failed test and pytest's closing line: what a selection
    that does not pass is reported with."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    first = [line for line in lines if line.startswith(_FAILURE_PREFIXES)]
    return "; ".join(first[:1] + lines[-1:])[:_NOTE_CHARS]


@dataclass
class Mutation:
    name: str
    path: Path
    old: str
    new: str
    tests: Sequence[str]
    count: int = 1

    @classmethod
    def from_spec(cls, entry: Dict, root: Path) -> "Mutation":
        missing = {"name", "file", "old", "new", "tests"} - set(entry)
        if missing:
            raise ValueError(f"mutation is missing {sorted(missing)}: {entry}")
        return cls(name=entry["name"], path=root / entry["file"],
                   old=entry["old"], new=entry["new"],
                   tests=tuple(entry["tests"]), count=entry.get("count", 1))


@dataclass
class Outcome:
    mutation: Mutation
    verdict: str
    detail: str = ""
    # Every test that failed with the mutation in place; filled only by a
    # run that names its tests.
    killers: Tuple[str, ...] = ()


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:12]


def _run_tests(tests: Sequence[str], root: Path,
               name_tests: bool = False) -> SelectionRun:
    """Run a selection; with a mutation in place, passing means it
    survived. A run that names its tests goes to the end of the selection
    instead of stopping at the first failure."""
    if name_tests:
        command = [sys.executable, str(Path(__file__).resolve()),
                   _NAMING_RUN, *tests, *_PYTEST_ARGS]
    else:
        command = [sys.executable, "-m", "pytest", *tests, *_PYTEST_ARGS,
                   *_STOP_AT_FIRST_FAILURE]
    try:
        # (a byte that is no letter here is no reason to stop half-way)
        result = subprocess.run(command, cwd=root, capture_output=True,
                                text=True, errors="replace", timeout=_TEST_TIMEOUT_S,
                                env={**os.environ, **_NO_BYTECODE})
    except subprocess.TimeoutExpired:
        return SelectionRun(passed=False,
                            note="the selection hung and was stopped")
    not_run = _PYTEST_NOT_RUN.get(result.returncode)
    if not_run is not None:
        return SelectionRun(passed=False, ran=False, note=not_run)
    failed, passed = _named_tests(result.stdout)
    if result.returncode == _PYTEST_PASSED:
        return SelectionRun(passed=True, passed_tests=passed)
    return SelectionRun(passed=False, note=_what_failed(result.stdout),
                        failed_tests=failed, passed_tests=passed)


def baselines(mutations: Sequence[Mutation], root: Path,
              name_tests: bool = False) -> Dict[Tuple[str, ...], SelectionRun]:
    """Every test selection of the mutations, run once on the untouched
    tree."""
    return {selection: _run_tests(selection, root, name_tests)
            for selection in sorted({tuple(m.tests) for m in mutations})}


def failing_baselines(runs: Dict[Tuple[str, ...], SelectionRun]) -> List[str]:
    """Test selections that do not pass on the untouched tree, each with
    the reason."""
    problems: List[str] = []
    for selection, run in runs.items():
        if not run.passed:
            reason = (run.note if not run.ran
                      else f"fails without any mutation ({run.note})")
            problems.append(f"{' '.join(selection)}: {reason}")
    return problems


def apply_one(mutation: Mutation, root: Path,
              name_tests: bool = False) -> Outcome:
    """Apply one mutation, run its tests, put the file back as it was."""
    path = mutation.path
    if not path.exists():
        return Outcome(mutation, SKIPPED, f"no such file: {path}")

    original = path.read_bytes()
    text = original.decode("utf-8")
    found = text.count(mutation.old)
    if found != mutation.count:
        return Outcome(mutation, SKIPPED,
                       f"text found {found} times, expected {mutation.count}")

    mutated = text.replace(mutation.old, mutation.new)
    if mutated == text:
        return Outcome(mutation, SKIPPED, "replacement changed nothing")

    try:
        # Bytes, with the file's own line endings kept: a text-mode write
        # would turn a one-line mutation into a whole-file rewrite.
        path.write_bytes(mutated.encode("utf-8"))
        run = _run_tests(mutation.tests, root, name_tests)
    finally:
        path.write_bytes(original)
        restored = path.read_bytes()
        if restored != original:
            raise SystemExit(
                f"FATAL: {path} was not restored "
                f"({_digest(original)} -> {_digest(restored)}). "
                "Fix the file by hand before doing anything else.")

    if not run.ran:
        return Outcome(mutation, SKIPPED, run.note)
    if run.passed:
        return Outcome(mutation, SURVIVED,
                       "tests passed with the mutation in place")
    return Outcome(mutation, KILLED, run.note, killers=run.failed_tests)


def kill_report(outcomes: Sequence[Outcome],
                tests_run: Sequence[str]) -> List[str]:
    """Who killed what, in lines: the killers of each mutation, then the
    tests of the selections by what the table says of them."""
    killed = [o for o in outcomes if o.verdict == KILLED]
    alone: Dict[str, int] = {}
    kills: Dict[str, int] = {}
    lines = ["", "Killers of each mutation:"]
    for outcome in killed:
        if not outcome.killers:
            lines.append(f"  {outcome.mutation.name} — killed, but no test "
                         f"was named ({outcome.detail})")
            continue
        lines.append(f"  {outcome.mutation.name} — {len(outcome.killers)}")
        lines.extend(f"      {test}" for test in outcome.killers)
        for test in outcome.killers:
            kills[test] = kills.get(test, 0) + 1
        if len(outcome.killers) == 1:
            only = outcome.killers[0]
            alone[only] = alone.get(only, 0) + 1

    def group(title: str, members: Sequence[str]) -> None:
        lines.extend(["", f"{title}: {len(members)}"])
        lines.extend(f"  {member}" for member in members)

    group("Tests that alone kill a mutation (without one of them a "
          "mutation survives)",
          [f"{test} — alone on {alone[test]} of the {kills[test]} it kills"
           for test in kills if test in alone])
    group("Tests that kill only what another test also kills",
          [f"{test} — {kills[test]}" for test in kills if test not in alone])
    group("Tests of the selections that killed nothing of this table",
          [test for test in tests_run if test not in kills])
    return lines


def load_spec(spec: Path, root: Path) -> List[Mutation]:
    namespace = runpy.run_path(str(spec))
    table = namespace.get("MUTATIONS")
    if not table:
        raise SystemExit(f"{spec} defines no MUTATIONS")
    return [Mutation.from_spec(entry, root) for entry in table]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("spec", type=Path, help="Python file with MUTATIONS")
    parser.add_argument("--root", type=Path, default=None,
                        help="project root the paths are relative to "
                             "(default: the directory above tools/)")
    parser.add_argument("--only", type=int, nargs="*", default=None,
                        help="indices from --list to run")
    parser.add_argument("--list", action="store_true",
                        help="print the table and stop")
    parser.add_argument("--killers", action="store_true",
                        help="run every selection to the end and name every "
                             "test that fails under each mutation (slower: "
                             "no stop at the first failure)")
    args = parser.parse_args(argv)

    root = (args.root or Path(__file__).resolve().parent.parent).resolve()
    mutations = load_spec(args.spec.resolve(), root)

    if args.list:
        for index, mutation in enumerate(mutations):
            print(f"{index:3d}  {mutation.name}")
            print(f"     {mutation.path.relative_to(root)} :: "
                  f"{' '.join(mutation.tests)}")
        return 0

    chosen = (mutations if args.only is None
              else [mutations[i] for i in args.only])
    untouched = baselines(chosen, root, args.killers)
    problems = failing_baselines(untouched)
    if problems:
        print("Nothing was mutated: these selections do not pass on the "
              "untouched tree, and against them every mutation would look "
              "killed:")
        for problem in problems:
            print(f"  {problem}")
        return 1
    outcomes: List[Outcome] = []
    for index, mutation in enumerate(chosen):
        print(f"[{index + 1}/{len(chosen)}] {mutation.name} ... ",
              end="", flush=True)
        outcome = apply_one(mutation, root, args.killers)
        outcomes.append(outcome)
        print(outcome.verdict + (f" — {outcome.detail}"
                                 if outcome.detail else ""))

    killed = [o for o in outcomes if o.verdict == KILLED]
    survived = [o for o in outcomes if o.verdict == SURVIVED]
    skipped = [o for o in outcomes if o.verdict == SKIPPED]

    print(f"\n{len(killed)}/{len(outcomes)} killed, "
          f"{len(survived)} survived, {len(skipped)} skipped")
    for outcome in survived + skipped:
        print(f"  {outcome.verdict}: {outcome.mutation.name}"
              f"{' — ' + outcome.detail if outcome.detail else ''}")
    if args.killers:
        tests_run = dict.fromkeys(test for run in untouched.values()
                                  for test in run.passed_tests)
        print("\n".join(kill_report(outcomes, tuple(tests_run))))
    # A survivor is a hole in the suite and a skip is an unanswered
    # question; neither may pass for success.
    return 0 if not survived and not skipped else 1


# ── the pytest side of a run that names its tests ──

def pytest_terminal_summary(terminalreporter: "TerminalReporter") -> None:
    """Print how every test ended, one marked line each."""
    for ended in (_ENDED_PASSED, *_ENDED_BADLY):
        for report in terminalreporter.stats.get(ended, []):
            terminalreporter.write_line(
                f"{_NAME_MARK}{ended} {report.nodeid}")


def _pytest_naming_its_tests(argv: Sequence[str]) -> int:
    """pytest with this module as its plugin: what a naming run starts in
    place of ``-m pytest``."""
    import pytest
    # Started as a script, the interpreter put this file's folder first on
    # the import path, where ``-m pytest`` has the working folder; the tests
    # must meet the same path in both kinds of run.
    if sys.path and Path(sys.path[0]).resolve() == Path(__file__).resolve().parent:
        sys.path[0] = os.getcwd()
    return int(pytest.main(list(argv), plugins=[sys.modules[__name__]]))


if __name__ == "__main__":
    if sys.argv[1:2] == [_NAMING_RUN]:
        raise SystemExit(_pytest_naming_its_tests(sys.argv[2:]))
    raise SystemExit(main())
