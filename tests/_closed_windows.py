"""The garbage collector runs in a test process only between tests and
only in a way Qt survives; a widget a test left is deleted after it.

A widget a test drops is garbage together with its plots, scenes,
layouts and items: cycles of Python wrappers over C++ objects. Breaking
such a cycle, the collector clears the wrappers one by one in the order
of its own lists, and clearing a wrapper that has a parent hands the
ownership of its C++ object back to Python. A child cleared before its
parent therefore deletes its C++ object while the C++ parent still holds
it. A QObject or a graphics item tells its owner when it is deleted; a
layout item (QWidgetItem, QSpacerItem) does not, and its layout deletes
it a second time: heap corruption or an access violation, inside
whatever test the collector happened to start in. Such items have
wrappers in every panel: ``itemAt`` makes one, and so does the binding
itself whenever a layout goes into another layout or a row into a form.
The order of the lists follows the history of the generations, so the
same file passes alone and kills the process after other files; a
collection between tests dies the same way, it is the order that kills,
not the moment.

So the automatic collector is off in every process that runs tests, and
the garbage is collected after a test, in four steps: it is found
without being freed; every C++ object in it that Python made and owns
is deleted first — its C++ owner deletes the children in its own order
and their wrappers are told, as when a window is deleted in the running
program; what is then still alive belongs to C++ outside the garbage,
so its wrapper is told the object is not its own (an object made by
C++) or is kept away from the collector (made by Python: telling it
would not stop it); then the garbage is freed. An object C++ made and
handed to Python is left to that last step: deleting it by hand crashes
the binding. A collection is made only after a test that left enough
new objects behind — a test of pure logic seldom pays for one — and it
walks only what the tests made: what collecting the tests made is
frozen once, when the collection of the tests ends, and so are the parse
trees of the sources once a guard of conventions has read them — three
million objects no test lets go of, which made every collection after them
last for seconds.

What the current test holds is still held when its teardown collects
(pytest drops the arguments of a test after the teardown): it is freed
by the collection after a later test.

A window, a tab or a plot a test leaves is often no garbage at all.
Closed, it is kept by Qt with every widget it holds, until it is
deleted; and a slot that is a lambda over its owner keeps the owner from
where the collector does not look. By the end of a run a worker carried
a hundred thousand widgets. So after the fixtures of a test are
finalized every widget that has no parent is deleted, closed or not, as
if the test had handed it to ``qtbot``. What a fixture wider than the
test has made stays until that fixture is finalized.

A test of pure logic pays nothing more: neither the program nor Qt is
imported here — the binding is looked up only once something else has
imported it.
"""
from __future__ import annotations

import gc
import sys
import weakref
from types import ModuleType
from typing import Dict, Iterator, List, Optional

import pytest

# ── module local constants ──
_QT_WIDGETS_MODULE = "PySide6.QtWidgets"
_QT_CORE_MODULE = "PySide6.QtCore"
_BINDING_MODULE = "shiboken6"
# New tracked objects (made less freed) since the last collection that
# make the next one due: a main window left behind is some seven thousand
# of them in garbage, so a collection follows several such tests; one
# collection costs from a hundredth to a few tenths of a second. Twenty
# thousand held the memory of a worker no lower and spent twice the time.
COLLECT_AFTER_OBJECTS = 50_000
_SOURCES_MODULE = "tests._source_cache"
# So many parse trees more than at the last freezing are worth another: a
# guard reads a folder of the program at once, a test now and then one file.
FREEZE_AFTER_TREES = 50
# keys of what a collection reports
FOUND = "found"
DELETED = "deleted"
DISOWNED = "disowned"
KEPT = "kept"
FREED = "freed"

gc.disable()

# Wrappers made by Python whose C++ object belongs to a C++ owner alive
# outside the garbage: freed by the collector they would delete it under
# that owner. They are kept for the life of the process.
_kept_from_the_collector: List[object] = []

# How many parse trees there were at the last freezing.
_frozen_trees = 0

# The widgets made by the fixtures wider than a test that are in use.
_of_wider_fixtures: Dict[object, "weakref.WeakSet[object]"] = {}


def widgets_of_their_own() -> List[object]:
    """The widgets Python made that have no parent; none while Qt is not
    imported, or no application was made."""
    widgets, binding = sys.modules.get(_QT_WIDGETS_MODULE), _binding()
    application = widgets.QApplication.instance() if widgets is not None else None
    if application is None or binding is None:
        return []
    return [widget for widget in application.topLevelWidgets()
            if binding.createdByPython(widget) and widget.parent() is None]


def _is_in_use(widget: object) -> bool:
    """By a fixture wider than the test -- or by a thread that still runs:
    Qt aborts the process when such a thread is deleted."""
    core = sys.modules[_QT_CORE_MODULE]
    return (any(widget in made for made in _of_wider_fixtures.values())
            or any(thread.isRunning() for thread in widget.findChildren(core.QThread)))


def delete_what_is_left() -> None:
    """Delete the widgets of the test that is over, and give Qt its turn to
    delete what was told to delete itself: without a running event loop a
    deferred deletion waits for ever."""
    core = sys.modules.get(_QT_CORE_MODULE)
    if core is None or core.QCoreApplication.instance() is None:
        return
    for widget in widgets_of_their_own():
        if not _is_in_use(widget):
            widget.deleteLater()
    core.QCoreApplication.sendPostedEvents(
        None, core.QEvent.Type.DeferredDelete)


def find_garbage() -> List[object]:
    """Everything a full collection would free, found without freeing
    it: the caller holds the only references."""
    flags = gc.get_debug()
    known = len(gc.garbage)
    gc.set_debug(flags | gc.DEBUG_SAVEALL)
    try:
        gc.collect()
    finally:
        gc.set_debug(flags)
    found = gc.garbage[known:]
    del gc.garbage[known:]
    return found


def _binding() -> Optional[ModuleType]:
    return sys.modules.get(_BINDING_MODULE)


def _lives_in_another_thread(wrapper: object) -> bool:
    """A QObject of another thread is not deleted from this one, nor a
    thread still running (Qt aborts the process for that)."""
    core = sys.modules.get(_QT_CORE_MODULE)
    if core is None or not isinstance(wrapper, core.QObject):
        return False
    if isinstance(wrapper, core.QThread) and wrapper.isRunning():
        return True
    application = core.QCoreApplication.instance()
    if application is None:
        return False
    its_thread, this_thread = wrapper.thread(), application.thread()
    return its_thread is not this_thread


def make_harmless(garbage: List[object]) -> Dict[str, int]:
    """Leave no wrapper in ``garbage`` that could delete a C++ object
    its C++ owner still holds; return what was done, by kind."""
    done = {DELETED: 0, DISOWNED: 0, KEPT: 0}
    binding = _binding()
    if binding is None:
        return done
    # by its type, not isinstance: a mock made with the spec of a Qt class
    # passes isinstance and is refused by the binding
    wrappers = [obj for obj in garbage
                if issubclass(type(obj), binding.Shiboken.Object)]
    for wrapper in wrappers:
        # An object made by C++ and handed to Python (a pixmap or an image
        # returned by value) is left to the collector: deleting it by hand
        # crashes the binding, freeing it the usual way does not.
        if not (binding.isValid(wrapper) and binding.ownedByPython(wrapper)
                and binding.createdByPython(wrapper)):
            continue
        if _lives_in_another_thread(wrapper):
            _kept_from_the_collector.append(wrapper)
            done[KEPT] += 1
            continue
        binding.delete(wrapper)
        done[DELETED] += 1
    for wrapper in wrappers:
        if not binding.isValid(wrapper) or binding.ownedByPython(wrapper):
            continue
        if binding.createdByPython(wrapper):
            _kept_from_the_collector.append(wrapper)
            done[KEPT] += 1
        else:
            binding.invalidate(wrapper)
            done[DISOWNED] += 1
    return done


def collect_garbage() -> Dict[str, int]:
    """A full collection Qt survives; return what it found and did."""
    garbage = find_garbage()
    done = make_harmless(garbage)
    done[FOUND] = len(garbage)
    del garbage
    done[FREED] = gc.collect()
    return done


def collection_due() -> bool:
    """Enough new objects since the last collection to make another."""
    return gc.get_count()[0] >= COLLECT_AFTER_OBJECTS


def freeze_what_collection_made() -> None:
    """What collecting the tests made lives as long as the process: it
    is collected once and frozen, so that a collection after a test
    walks only what the tests made."""
    collect_garbage()
    gc.freeze()


def freeze_the_sources() -> bool:
    """Take the parse trees read since the last time out of every collection
    to come; tell whether there was enough of them. Called right after a
    collection, with the garbage gone: what is alive beside them is frozen
    with them, and a guard holds no window."""
    global _frozen_trees
    sources = sys.modules.get(_SOURCES_MODULE)
    trees = sources.trees_kept() if sources is not None else 0
    if trees - _frozen_trees < FREEZE_AFTER_TREES:
        return False
    _frozen_trees = trees
    gc.freeze()
    return True


def pytest_collection_finish(session: pytest.Session) -> None:
    freeze_what_collection_made()


@pytest.hookimpl(hookwrapper=True)
def pytest_fixture_setup(
    fixturedef: "pytest.FixtureDef[object]", request: pytest.FixtureRequest,
) -> Iterator[None]:
    if fixturedef.scope == "function":
        yield
        return
    before = weakref.WeakSet(widgets_of_their_own())
    yield
    _of_wider_fixtures[fixturedef] = weakref.WeakSet(
        widget for widget in widgets_of_their_own() if widget not in before)


def pytest_fixture_post_finalizer(
    fixturedef: "pytest.FixtureDef[object]", request: pytest.FixtureRequest,
) -> None:
    _of_wider_fixtures.pop(fixturedef, None)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_teardown(item: pytest.Item) -> Iterator[None]:
    yield
    delete_what_is_left()
    if collection_due():
        collect_garbage()
        freeze_the_sources()
