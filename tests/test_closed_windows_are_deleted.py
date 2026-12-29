"""The garbage collector runs in a test process only between tests and
only in a way Qt survives; a widget a test left is deleted after it.

A worker of a parallel run used to die now and then ("worker crashed",
each time on another test): the collector, breaking a cycle of wrappers
a test had dropped, reached a layout item before its layout, and the
item was deleted twice. And every window, tab and plot a test only
closed stayed in the worker with all it holds. See
``tests/_closed_windows.py``.
"""
from __future__ import annotations

import gc
import inspect
import os
import subprocess
import sys
import weakref
from pathlib import Path
from typing import Callable, List

import pytest

import PySide6
import pyqtgraph as pg
import shiboken6
from PySide6.QtCore import QObject, QThread
from PySide6.QtWidgets import QApplication, QDialog, QLabel, QVBoxLayout, QWidget

from tests import _closed_windows, _qt_collector_probe, _source_cache, conftest
from tests._main_window import main_window

# ── module local constants ──
_ROOT = Path(__file__).resolve().parents[1]
# a process that imports Qt, makes fifty windows and collects them
_PROBE_LIMIT_S = 60
# the binding from which a plain collection of a layout item is survived
_SURVIVES_IT_SINCE = (6, 12)
_CYCLES_OF_PLAIN_OBJECTS = 10


def _probe(how: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", _qt_collector_probe.__name__, how],
        cwd=_ROOT, capture_output=True, text=True, timeout=_PROBE_LIMIT_S,
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})


def _dropped_window(qapp: QApplication) -> List[bool]:
    """A window with a label in its layout, the layout item wrapped, all
    in one cycle and dropped; what tells that the label was deleted."""
    deleted = []
    window = QWidget()
    layout = QVBoxLayout(window)
    label = QLabel("x")
    layout.addWidget(label)
    label.destroyed.connect(lambda: deleted.append(True))
    window.cycle = [window, layout.itemAt(0)]
    return deleted


class _Fixture:
    """What the hooks read of a fixture, set up and finalized by hand."""

    def __init__(self, scope: str) -> None:
        self.scope = scope

    def set_up(self, make: Callable[[], QWidget]) -> QWidget:
        steps = inspect.unwrap(_closed_windows.pytest_fixture_setup)(self, None)
        next(steps)
        made = make()
        with pytest.raises(StopIteration):
            next(steps)
        return made

    def finalize(self) -> None:
        _closed_windows.pytest_fixture_post_finalizer(self, None)


@pytest.mark.usefixtures("qapp")
class TestAWidgetLeftIsDeleted:

    @pytest.mark.parametrize("closed", [True, False])
    @pytest.mark.parametrize("make", [QWidget, QDialog, pg.PlotWidget])
    def test_closed_or_not(self, make: Callable[[], QWidget], closed: bool) -> None:
        left = make()
        left.show()
        if closed:
            left.close()
        _closed_windows.delete_what_is_left()
        assert not shiboken6.isValid(left)

    def test_a_main_window(self) -> None:
        with main_window() as window:
            pass
        assert shiboken6.isValid(window)
        _closed_windows.delete_what_is_left()
        assert not shiboken6.isValid(window)

    def test_one_its_owner_holds_by_a_lambda(self) -> None:
        """The collector does not see that reference: dropped, the widget
        stayed for the life of the process."""
        def dropped() -> "weakref.ref[QLabel]":
            label = QLabel("x")
            label.linkActivated.connect(lambda: label.clear())
            return weakref.ref(label)

        gone = dropped()
        _closed_windows.collect_garbage()
        assert gone() is not None
        _closed_windows.delete_what_is_left()
        _closed_windows.collect_garbage()
        assert gone() is None

    @pytest.mark.parametrize("scope", ["class", "module", "session"])
    def test_what_a_wider_fixture_made_stays_until_it_is_finalized(self, scope: str) -> None:
        fixture = _Fixture(scope)
        kept = fixture.set_up(QWidget)
        dialog = QDialog(kept)
        _closed_windows.delete_what_is_left()
        assert shiboken6.isValid(kept)
        # (a window of its own, and yet it goes with its parent)
        assert dialog.isWindow() and shiboken6.isValid(dialog)
        fixture.finalize()
        _closed_windows.delete_what_is_left()
        assert not shiboken6.isValid(kept) and not shiboken6.isValid(dialog)

    def test_what_a_fixture_of_the_test_made_does_not(self) -> None:
        made = _Fixture("function").set_up(QWidget)
        _closed_windows.delete_what_is_left()
        assert not shiboken6.isValid(made)

    def test_what_was_there_before_a_wider_fixture_is_not_of_it(self) -> None:
        before, fixture = QWidget(), _Fixture("class")
        kept = fixture.set_up(QWidget)
        try:
            _closed_windows.delete_what_is_left()
            assert not shiboken6.isValid(before) and shiboken6.isValid(kept)
        finally:
            fixture.finalize()

    def test_one_with_a_thread_still_running_waits_for_it(self) -> None:
        """Qt aborts the process when a running thread is deleted."""
        left = QWidget()
        thread = QThread(left)
        thread.start()
        _closed_windows.delete_what_is_left()
        assert shiboken6.isValid(left)
        thread.quit()
        assert thread.wait(_PROBE_LIMIT_S * 1000)
        _closed_windows.delete_what_is_left()
        assert not shiboken6.isValid(left)


class TestAWindowLeavesNothingInTheProgram:

    def test_its_parts_are_freed_with_it(self, qapp: QApplication) -> None:
        """A slot that is a lambda over ``self`` holds its owner from where the
        collector does not look: the amplifier tab outlived its window, with
        three plots and their menus."""
        with main_window() as window:
            parts = {name: weakref.ref(part) for name, part in vars(window).items()
                     if isinstance(part, QObject)}
        assert len(parts) > 50
        del window
        _closed_windows.delete_what_is_left()
        _closed_windows.collect_garbage()
        assert [name for name, part in parts.items() if part() is not None] == []


class TestTheAutomaticCollectorDoesNotRun:

    def test_it_is_switched_off(self) -> None:
        """Started in the middle of a test it takes the Qt objects of
        earlier tests apart, and the process dies of it."""
        assert not gc.isenabled()

    def test_the_helper_switches_it_off_when_imported(self) -> None:
        """Not a fixture and not a hook: nothing of a run comes before
        the import of the configuration of the tests."""
        import ast

        tree = ast.parse(Path(_closed_windows.__file__).read_text(
            encoding="utf-8"))
        at_import = [ast.unparse(node) for node in tree.body
                     if isinstance(node, ast.Expr)
                     and isinstance(node.value, ast.Call)]
        assert at_import == ["gc.disable()"]

    def test_no_test_and_no_code_of_the_program_starts_it(self) -> None:
        """A plain collection asked for by hand kills the process just
        the same: only the helper collects, the probe shows why."""
        allowed = {Path(__file__).name, Path(_closed_windows.__file__).name,
                   Path(_qt_collector_probe.__file__).name}
        asked = []
        for folder in ("app", "lm19", "tests"):
            for path in sorted((_ROOT / folder).rglob("*.py")):
                if path.name in allowed:
                    continue
                text = path.read_text(encoding="utf-8")
                if "gc.collect(" in text or "gc.enable(" in text:
                    asked.append(str(path.relative_to(_ROOT)))
        assert asked == []


class TestTheCollectionOfTheSuite:

    @pytest.mark.timeout(_PROBE_LIMIT_S * 2)
    def test_a_plain_collection_of_a_layout_item_kills_a_process(
        self,
    ) -> None:
        """Why the collector is not left to itself. A later binding (seen
        with PySide6 6.12) survives it; the suite collects in its own way
        for those that do not."""
        run = _probe(_qt_collector_probe.PLAIN)
        if run.returncode == 0 and PySide6.__version_info__[:2] >= _SURVIVES_IT_SINCE:
            assert _qt_collector_probe.DONE in run.stdout
            pytest.skip("this version of PySide6 survives a plain collection")
        assert _qt_collector_probe.DONE not in run.stdout
        assert "Garbage-collecting" in run.stderr, run.stderr[-2000:]

    @pytest.mark.timeout(_PROBE_LIMIT_S * 2)
    def test_the_same_garbage_collected_by_the_suite_is_survived(
        self,
    ) -> None:
        run = _probe(_qt_collector_probe.SUITE)
        assert run.returncode == 0, run.stderr[-2000:]
        assert _qt_collector_probe.DONE in run.stdout

    def test_a_dropped_window_is_freed_with_its_widgets(
        self, qapp: QApplication,
    ) -> None:
        deleted = _dropped_window(qapp)
        done = _closed_windows.collect_garbage()
        assert deleted == [True]
        assert done[_closed_windows.DELETED] >= 1
        assert done[_closed_windows.FOUND] >= done[_closed_windows.DELETED]

    def test_the_owner_is_deleted_before_anything_is_freed(
        self, qapp: QApplication,
    ) -> None:
        """The order is the whole cure: the C++ owner first, by C++."""
        _closed_windows.collect_garbage()   # what earlier tests dropped
        deleted = _dropped_window(qapp)
        garbage = _closed_windows.find_garbage()
        assert deleted == [], "found, not freed"
        windows = [obj for obj in garbage if type(obj) is QWidget]
        items = [obj for obj in garbage
                 if type(obj).__name__ == "QWidgetItem"]
        assert len(windows) == 1 and len(items) == 1
        done = _closed_windows.make_harmless(garbage)
        assert deleted == [True]
        assert not shiboken6.isValid(windows[0])
        assert not shiboken6.isValid(items[0]), (
            "the wrapper of the item is told by the deletion of its owner")
        assert done[_closed_windows.DELETED] >= 1
        del garbage, windows, items
        _closed_windows.collect_garbage()

    def test_the_garbage_is_freed(self) -> None:
        class Node:
            pass

        made = _CYCLES_OF_PLAIN_OBJECTS
        for _ in range(made):
            node = Node()
            node.cycle = node
        del node
        done = _closed_windows.collect_garbage()
        assert done[_closed_windows.FREED] >= made
        assert not [obj for obj in gc.get_objects() if type(obj) is Node]

    def test_found_garbage_is_not_freed_and_garbage_is_left_as_it_was(
        self,
    ) -> None:
        class Node:
            pass

        node = Node()
        node.cycle = node
        ident = id(node)
        before = list(gc.garbage)
        del node
        found = _closed_windows.find_garbage()
        assert [obj for obj in found if id(obj) == ident]
        assert gc.garbage == before
        assert not gc.get_debug() & gc.DEBUG_SAVEALL
        del found

    def test_a_wrapper_of_an_object_cpp_made_and_still_owned_is_disowned(
        self, qapp: QApplication,
    ) -> None:
        """Its C++ owner lives on (a scroll area keeps its viewport): the
        wrapper must never delete the object."""
        from PySide6.QtWidgets import QScrollArea

        owner = QScrollArea()
        viewport = owner.viewport()
        assert not shiboken6.createdByPython(viewport)
        assert not shiboken6.ownedByPython(viewport)
        done = _closed_windows.make_harmless([viewport])
        assert done == {_closed_windows.DELETED: 0,
                        _closed_windows.DISOWNED: 1, _closed_windows.KEPT: 0}
        assert not shiboken6.isValid(viewport)
        assert owner.viewport().isWidgetType(), "the object is untouched"
        owner.deleteLater()

    def test_a_mock_that_passes_for_a_qt_object_is_left_alone(
        self, qapp: QApplication,
    ) -> None:
        """Tests drop mocks made with the spec of a Qt class: they pass
        ``isinstance`` and the binding refuses them."""
        from unittest.mock import MagicMock

        mock = MagicMock(spec=QObject)
        assert isinstance(mock, shiboken6.Shiboken.Object)
        done = _closed_windows.make_harmless([mock, QObject()])
        assert done == {_closed_windows.DELETED: 1,
                        _closed_windows.DISOWNED: 0, _closed_windows.KEPT: 0}

    def test_an_object_made_by_cpp_and_owned_by_python_is_left_alone(
        self, qapp: QApplication,
    ) -> None:
        """A pixmap returned by value: deleting it by hand would crash the
        binding; the collector frees it the usual way."""
        from PySide6.QtGui import QImage, QPixmap

        image = QImage(8, 8, QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(0)
        pixmap = QPixmap.fromImage(image)
        assert shiboken6.ownedByPython(pixmap)
        assert not shiboken6.createdByPython(pixmap)
        done = _closed_windows.make_harmless([pixmap])
        assert done == {_closed_windows.DELETED: 0,
                        _closed_windows.DISOWNED: 0, _closed_windows.KEPT: 0}
        assert shiboken6.isValid(pixmap)
        assert pixmap.width() == image.width()

    def test_a_wrapper_made_by_python_and_owned_by_cpp_is_kept(
        self, qapp: QApplication,
    ) -> None:
        """Telling it would not stop it: it is kept from the collector."""
        owner = QWidget()
        child = QLabel("x", owner)
        kept = list(_closed_windows._kept_from_the_collector)
        try:
            done = _closed_windows.make_harmless([child])
            assert done[_closed_windows.KEPT] == 1
            assert _closed_windows._kept_from_the_collector[-1] is child
            assert shiboken6.isValid(child)
        finally:
            _closed_windows._kept_from_the_collector[:] = kept
            owner.deleteLater()

    def test_an_object_of_another_thread_is_not_deleted_from_this_one(
        self, qapp: QApplication, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        moved, here = QObject(), QObject()
        monkeypatch.setattr(_closed_windows, "_lives_in_another_thread",
                            lambda wrapper: wrapper is moved)
        kept = list(_closed_windows._kept_from_the_collector)
        try:
            done = _closed_windows.make_harmless([moved, here])
            assert done == {_closed_windows.DELETED: 1,
                            _closed_windows.DISOWNED: 0,
                            _closed_windows.KEPT: 1}
            assert shiboken6.isValid(moved)
            assert not shiboken6.isValid(here)
        finally:
            _closed_windows._kept_from_the_collector[:] = kept

    def test_an_object_of_another_thread_is_told_apart(
        self, qapp: QApplication,
    ) -> None:
        other = QThread()

        class Elsewhere(QObject):
            """Says it lives in another thread without moving there."""

            def thread(self) -> QThread:
                return other

        assert _closed_windows._lives_in_another_thread(Elsewhere())
        assert not _closed_windows._lives_in_another_thread(QObject())
        assert not _closed_windows._lives_in_another_thread(object())

    def test_a_running_thread_is_not_deleted(self, qapp: QApplication) -> None:
        """Deleting a QThread that still runs aborts the process."""
        running = QThread()
        running.start()
        try:
            assert _closed_windows._lives_in_another_thread(running)
        finally:
            running.quit()
            assert running.wait(_PROBE_LIMIT_S * 1000)
        assert not _closed_windows._lives_in_another_thread(running)

    def test_a_collection_is_due_after_enough_new_objects(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        limit = _closed_windows.COLLECT_AFTER_OBJECTS
        monkeypatch.setattr(gc, "get_count", lambda: (limit - 1, 0, 0))
        assert not _closed_windows.collection_due()
        monkeypatch.setattr(gc, "get_count", lambda: (limit, 0, 0))
        assert _closed_windows.collection_due()


class TestTheHookOfTheSuite:

    def test_the_suite_picks_the_hooks_up(self) -> None:
        hooks = [name for name in vars(_closed_windows) if name.startswith("pytest_")]
        assert len(hooks) == 4
        assert [name for name in hooks
                if getattr(conftest, name, None) is not getattr(_closed_windows, name)] == []

    def test_what_collecting_made_is_frozen_in_this_process(self) -> None:
        assert gc.get_freeze_count() > 0

    def test_the_end_of_collecting_collects_then_freezes(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        calls = []
        monkeypatch.setattr(_closed_windows, "collect_garbage",
                            lambda: calls.append("collect"))
        monkeypatch.setattr(gc, "freeze", lambda: calls.append("freeze"))
        _closed_windows.pytest_collection_finish(session=None)
        assert calls == ["collect", "freeze"]

    def test_the_sources_the_guards_read_are_frozen_once(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Three million objects: walked by every collection after them, they
        made each last for seconds. A file or two more is no reason to freeze
        again what is alive."""
        frozen = []
        enough = _closed_windows.FREEZE_AFTER_TREES
        monkeypatch.setattr(gc, "freeze", lambda: frozen.append(True))
        monkeypatch.setattr(_closed_windows, "_frozen_trees", 0)
        told = []
        for trees in (enough - 1, enough, enough + 2, 2 * enough - 1, 2 * enough):
            monkeypatch.setattr(_source_cache, "trees_kept", lambda trees=trees: trees)
            told.append(_closed_windows.freeze_the_sources())
        assert told == [False, True, False, False, True]
        assert len(frozen) == 2

    def test_the_trees_kept_are_counted(self) -> None:
        _source_cache.tree("lm19/constants.py")
        kept = _source_cache.trees_kept()
        assert kept == _source_cache.tree.cache_info().currsize >= 1

    @pytest.mark.parametrize("due", [True, False])
    def test_the_fixtures_the_widgets_left_and_the_collection_when_due(
        self, due: bool, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """What is left is looked for when the fixtures are finalized; the
        collection comes last, and only when due."""
        calls = []
        source = inspect.unwrap(_closed_windows.pytest_runtest_teardown)
        monkeypatch.setattr(_closed_windows, "delete_what_is_left",
                            lambda: calls.append("left"))
        monkeypatch.setattr(_closed_windows, "collection_due", lambda: due)
        monkeypatch.setattr(_closed_windows, "collect_garbage",
                            lambda: calls.append("collect"))
        monkeypatch.setattr(_closed_windows, "freeze_the_sources",
                            lambda: calls.append("freeze"))
        steps = source(item=None)
        next(steps)
        calls.append("fixtures")
        with pytest.raises(StopIteration):
            next(steps)
        expected = ["fixtures", "left"] + (["collect", "freeze"] if due else [])
        assert calls == expected

    def test_a_test_of_pure_logic_pays_nothing(self) -> None:
        """Neither Qt nor the program is imported by the helper."""
        import ast

        tree = ast.parse(Path(_closed_windows.__file__).read_text(
            encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module or "")
        assert not any(name.startswith(("PySide6", "shiboken", "app", "lm19"))
                       for name in imported), imported
