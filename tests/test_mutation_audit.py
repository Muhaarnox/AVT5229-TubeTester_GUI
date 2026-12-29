"""tools/mutation_audit.py: a selection pytest could not run is not a
kill; a selection that fails on the untouched tree stops the audit
before anything is mutated; the file always comes back byte for byte;
asked for the killers, it names every test that fails under a mutation.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pytest
from lm19.health import EMISSION_MODE_SINGLE

ROOT = Path(__file__).resolve().parents[1]
# A few interpreters start one after another.
_RUN_TIMEOUT_S = 120
_XDIST_ENV_PREFIX = "PYTEST_XDIST"
_NO_BYTECODE_ENV = "PYTHONDONTWRITEBYTECODE"

MODULE = ("def answer():\n    return 1\n\n\n"
          "def other():\n    return 5\n")
OLD = "    return 1\n"
KILLING = "    return 2\n"
HARMLESS = "    return 1 * 1\n"
OTHER_OLD = "    return 5\n"
OTHER_KILLING = "    return 6\n"
PASSING = ("from mod import answer\n\n\n"
           "def test_answer():\n    assert answer() == 1\n")
FAILING = ("from mod import answer\n\n\n"
           "def test_answer():\n    assert answer() == 2\n")
WITHOUT_TESTS = "VALUE = 1\n"
MISSING = "test_missing.py"

# With the answer changed: two tests fail, one passes and breaks in its
# teardown, two pass. With the other value changed: one test fails, alone.
SEVERAL = "test_several.py"
SEVERAL_TESTS = (
    "import pytest\n\nfrom mod import answer, other\n\n\n"
    "@pytest.fixture\ndef checked_after():\n"
    "    yield\n    assert answer() == 1\n\n\n"
    "def test_first():\n    assert answer() == 1\n\n\n"
    "def test_second():\n    assert answer() == 1\n\n\n"
    "def test_broken_after(checked_after):\n    assert True\n\n\n"
    "def test_other():\n    assert other() == 5\n\n\n"
    "def test_idle():\n    assert True\n")
FIRST, SECOND, BROKEN_AFTER, OTHER, IDLE = (
    f"{SEVERAL}::test_{name}"
    for name in ("first", "second", "broken_after", "other", "idle"))
ANSWER = "test_passing.py::test_answer"

# The folder of the harness holds other tools; a test must not be able to
# import any of them by its bare name in one kind of run and not the other.
IMPORT_PATH = "test_import_path.py"
IMPORT_PATH_TESTS = (
    "import importlib.util\n\n\n"
    "def test_the_harness_is_not_importable():\n"
    "    assert importlib.util.find_spec('mutation_audit') is None\n")


def _load() -> Any:
    name = "mutation_audit"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "tools" / "mutation_audit.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


audit = _load()


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for key in list(os.environ):
        if key.startswith(_XDIST_ENV_PREFIX):
            monkeypatch.delenv(key)
    # The harness under test must keep bytecode out itself; a run of this
    # test under the harness would otherwise hand the setting down.
    monkeypatch.delenv(_NO_BYTECODE_ENV, raising=False)
    # Bytes: the mutation's text carries LF line ends, and a text-mode
    # write on Windows would turn them into CRLF.
    for name, text in (("mod.py", MODULE), ("test_passing.py", PASSING),
                       ("test_failing.py", FAILING),
                       ("test_without_tests.py", WITHOUT_TESTS),
                       (SEVERAL, SEVERAL_TESTS),
                       (IMPORT_PATH, IMPORT_PATH_TESTS)):
        (tmp_path / name).write_bytes(text.encode("utf-8"))
    return tmp_path


def _mutation(project: Path, tests: Sequence[str],
              new: str = KILLING) -> Any:
    return audit.Mutation(name="the answer changes", path=project / "mod.py",
                          old=OLD, new=new, tests=tuple(tests))


@pytest.mark.timeout(_RUN_TIMEOUT_S)
class TestHowASelectionEnded:
    def test_a_passing_selection(self, project: Path) -> None:
        run = audit._run_tests(("test_passing.py",), project)
        assert run.ran and run.passed

    def test_a_failing_selection_ran_and_says_what_failed(
            self, project: Path) -> None:
        run = audit._run_tests(("test_failing.py",), project)
        assert run.ran and not run.passed
        assert "test_failing.py::test_answer" in run.note
        assert "1 failed" in run.note

    @pytest.mark.parametrize("selection, words", [
        (MISSING, "could not run"),
        ("test_without_tests.py", "collected no tests"),
    ])
    def test_a_selection_pytest_could_not_run(
            self, project: Path, selection: str, words: str) -> None:
        run = audit._run_tests((selection,), project)
        assert not run.ran and not run.passed
        assert words in run.note


def _break_the_answer(project: Path) -> None:
    broken = MODULE.replace(OLD, KILLING)
    assert broken != MODULE
    (project / "mod.py").write_bytes(broken.encode("utf-8"))


@pytest.mark.timeout(_RUN_TIMEOUT_S)
class TestARunThatNamesItsTests:
    def test_a_usual_run_stops_at_the_first_failure_and_names_no_test(
            self, project: Path) -> None:
        _break_the_answer(project)
        run = audit._run_tests((SEVERAL,), project)
        assert run.ran and not run.passed
        assert "1 failed" in run.note
        assert run.failed_tests == () and run.passed_tests == ()

    def test_a_naming_run_goes_to_the_end_and_names_every_test(
            self, project: Path) -> None:
        _break_the_answer(project)
        run = audit._run_tests((SEVERAL,), project, name_tests=True)
        assert run.ran and not run.passed
        assert "2 failed" in run.note
        # the test that broke in its teardown passed first: it is named
        # once, with the failed
        assert run.failed_tests == (FIRST, SECOND, BROKEN_AFTER)
        assert run.passed_tests == (OTHER, IDLE)

    def test_a_naming_run_that_passes_names_what_ran(
            self, project: Path) -> None:
        run = audit._run_tests((SEVERAL,), project, name_tests=True)
        assert run.ran and run.passed
        assert run.failed_tests == ()
        assert run.passed_tests == (FIRST, SECOND, BROKEN_AFTER, OTHER, IDLE)

    def test_a_selection_a_naming_run_could_not_run(
            self, project: Path) -> None:
        run = audit._run_tests((MISSING,), project, name_tests=True)
        assert not run.ran and not run.passed
        assert "could not run" in run.note

    @pytest.mark.parametrize("name_tests", [False, True])
    def test_the_tests_meet_the_same_import_path_in_both_runs(
            self, project: Path, name_tests: bool) -> None:
        run = audit._run_tests((IMPORT_PATH,), project, name_tests)
        assert run.ran and run.passed, run.note


@pytest.mark.timeout(_RUN_TIMEOUT_S)
class TestOneMutation:
    def test_the_killers_are_named_when_asked_for(self, project: Path) -> None:
        original = (project / "mod.py").read_bytes()
        named = audit.apply_one(_mutation(project, [SEVERAL]), project,
                                name_tests=True)
        usual = audit.apply_one(_mutation(project, [SEVERAL]), project)
        assert named.verdict == usual.verdict == audit.KILLED
        assert named.killers == (FIRST, SECOND, BROKEN_AFTER)
        assert usual.killers == ()
        assert (project / "mod.py").read_bytes() == original

    def test_killed_survived_and_unanswered(self, project: Path) -> None:
        original = (project / "mod.py").read_bytes()
        killed = audit.apply_one(_mutation(project, ["test_passing.py"]),
                                 project)
        survived = audit.apply_one(
            _mutation(project, ["test_passing.py"], new=HARMLESS), project)
        unanswered = audit.apply_one(_mutation(project, [MISSING]), project)
        assert killed.verdict == audit.KILLED
        assert survived.verdict == audit.SURVIVED
        assert unanswered.verdict == audit.SKIPPED
        assert "could not run" in unanswered.detail
        assert (project / "mod.py").read_bytes() == original


def _members(lines: Sequence[str], title: str) -> List[str]:
    """The lines of a report under the heading that starts with ``title``,
    up to the blank line that ends them."""
    starts = [index for index, line in enumerate(lines)
              if line.startswith(title)]
    assert len(starts) == 1, (title, lines)
    members: List[str] = []
    for line in lines[starts[0] + 1:]:
        if not line:
            break
        members.append(line.strip())
    return members


KILLERS_TITLE = "Killers of each mutation"
ALONE_TITLE = "Tests that alone kill a mutation"
SHARED_TITLE = "Tests that kill only what another test also kills"
NOTHING_TITLE = "Tests of the selections that killed nothing"


class TestWhoKilledWhat:
    @staticmethod
    def _outcome(name: str, verdict: str, killers: Sequence[str] = (),
                 detail: str = "") -> Any:
        mutation = audit.Mutation(name=name, path=Path("mod.py"), old="a",
                                  new="b", tests=())
        return audit.Outcome(mutation, verdict, detail, tuple(killers))

    def _report(self) -> List[str]:
        # "both" kills two mutations and is alone on one of them; "helper"
        # kills only beside it; "idle" ran and killed nothing
        outcomes = [
            self._outcome("shared", audit.KILLED, ["t::both", "t::helper"]),
            self._outcome(EMISSION_MODE_SINGLE, audit.KILLED, ["t::both"]),
            self._outcome("hung", audit.KILLED, detail="it hung"),
            self._outcome("open", audit.SURVIVED),
        ]
        return audit.kill_report(outcomes,
                                 ("t::both", "t::helper", "t::idle"))

    def test_every_killed_mutation_lists_its_killers(self) -> None:
        listed = _members(self._report(), KILLERS_TITLE)
        assert [line for line in listed if line.startswith("t::")] == [
            "t::both", "t::helper", "t::both"]
        heads = [line for line in listed if not line.startswith("t::")]
        assert [head.split(" ")[0] for head in heads] == [
            "shared", EMISSION_MODE_SINGLE, "hung"]
        assert heads[0].endswith(" 2") and heads[1].endswith(" 1")
        assert "no test was named (it hung)" in heads[2]

    def test_a_test_alone_on_one_mutation_is_not_among_the_spare(self) -> None:
        lines = self._report()
        alone = _members(lines, ALONE_TITLE)
        assert len(alone) == 1 and alone[0].startswith("t::both ")
        assert alone[0].endswith("alone on 1 of the 2 it kills")
        shared = _members(lines, SHARED_TITLE)
        assert len(shared) == 1 and shared[0].startswith("t::helper ")
        assert shared[0].endswith(" 1")
        assert _members(lines, NOTHING_TITLE) == ["t::idle"]

    def test_every_group_says_how_many_it_holds(self) -> None:
        lines = self._report()
        for title in (ALONE_TITLE, SHARED_TITLE, NOTHING_TITLE):
            heading = [line for line in lines if line.startswith(title)]
            assert heading and heading[0].endswith(": 1"), heading


@pytest.mark.timeout(_RUN_TIMEOUT_S)
class TestTheWholeAudit:
    @staticmethod
    def _run_table(project: Path, entries: Sequence[Dict],
                   *flags: str) -> int:
        spec = project / "spec.py"
        spec.write_text(f"MUTATIONS = {list(entries)!r}\n", encoding="utf-8")
        return audit.main([str(spec), "--root", str(project), *flags])

    @classmethod
    def _run(cls, project: Path, tests: Sequence[str]) -> int:
        entry = {"name": "the answer changes", "file": "mod.py",
                 "old": OLD, "new": KILLING, "tests": list(tests)}
        return cls._run_table(project, [entry])

    def test_a_kill_is_reported(self, project: Path,
                                capsys: pytest.CaptureFixture) -> None:
        assert self._run(project, ["test_passing.py"]) == 0
        out = capsys.readouterr().out
        assert "1/1 killed" in out
        assert KILLERS_TITLE not in out

    def test_every_selection_is_run_on_the_untouched_tree(
            self, project: Path, capsys: pytest.CaptureFixture) -> None:
        """Two selections, and it is the later one that does not pass."""
        entries = [
            {"name": name, "file": "mod.py", "old": OLD, "new": KILLING,
             "tests": tests}
            for name, tests in (
                ("judged by a selection that passes", ["test_passing.py"]),
                ("judged by one that does not",
                 ["test_passing.py", "test_failing.py"]))]
        assert self._run_table(project, entries) == 1
        out = capsys.readouterr().out
        assert "Nothing was mutated" in out
        assert "[1/2]" not in out

    def test_asked_for_the_killers_the_audit_names_them(
            self, project: Path, capsys: pytest.CaptureFixture) -> None:
        entries = [
            {"name": "the answer changes", "file": "mod.py", "old": OLD,
             "new": KILLING, "tests": [SEVERAL, "test_passing.py"]},
            {"name": "the other changes", "file": "mod.py",
             "old": OTHER_OLD, "new": OTHER_KILLING, "tests": [SEVERAL]},
        ]
        original = (project / "mod.py").read_bytes()
        assert self._run_table(project, entries, "--killers") == 0
        lines = capsys.readouterr().out.splitlines()
        assert "2/2 killed, 0 survived, 0 skipped" in lines
        listed = _members(lines, KILLERS_TITLE)
        assert [line for line in listed if "::" in line] == [
            FIRST, SECOND, ANSWER, BROKEN_AFTER, OTHER]
        assert [line.split(" ")[0]
                for line in _members(lines, ALONE_TITLE)] == [OTHER]
        assert [line.split(" ")[0]
                for line in _members(lines, SHARED_TITLE)] == [
            FIRST, SECOND, ANSWER, BROKEN_AFTER]
        # known only from the runs on the untouched tree
        assert _members(lines, NOTHING_TITLE) == [IDLE]
        assert (project / "mod.py").read_bytes() == original

    def test_no_bytecode_is_left_to_be_taken_for_current(
            self, project: Path) -> None:
        """The mutation has the length of the original: bytecode cached by
        the untouched run could pass for the mutated source."""
        assert len(KILLING) == len(OLD)
        self._run(project, ["test_passing.py"])
        cached = list((project / "__pycache__").glob("mod.*.pyc"))
        assert cached == [], cached

    @pytest.mark.parametrize("tests, words", [
        (["test_failing.py"], "fails without any mutation"),
        ([MISSING], "could not run"),
    ])
    def test_nothing_is_mutated_against_a_selection_that_does_not_pass(
            self, project: Path, capsys: pytest.CaptureFixture,
            tests: Sequence[str], words: str) -> None:
        original = (project / "mod.py").read_bytes()
        assert self._run(project, tests) == 1
        out = capsys.readouterr().out
        assert "Nothing was mutated" in out and words in out
        assert "[1/1]" not in out
        assert (project / "mod.py").read_bytes() == original
