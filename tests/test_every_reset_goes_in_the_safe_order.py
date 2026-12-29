"""Every reset of the window takes the outputs in the one safe order.

The screen goes first, the grid to its cutoff bias, then the anode, and the
heater last when it goes too (``lm19.safe_reset.ALL_OUTPUTS``). A reset
keeps the order its caller gives, so the order lives in ``safe_reset``
alone: the places that ask for a reset -- in the window and at the ends of
the S/R/K measurement -- say only whether the heater goes too. A list of
outputs written out at one of them is a copy of the order that can go wrong
by itself: the anode before the screen leaves the screen over the anode at
a failure or a stop. Each place is checked as it is, unsorted, and the
places are found in the code.
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Callable, Iterator, List, Set, Tuple
from unittest.mock import MagicMock

import pytest
from PySide6.QtWidgets import QMessageBox

from lm19 import protocol, safe_reset
from lm19.safe_reset import ALL_OUTPUTS, HV_OUTPUTS, VOLTAGES_ON_THE_TUBE, outputs_to_reset
from tests import _source_cache

_APP = _source_cache.PROGRAM / "app"
_OWNER_OF_THE_ORDER = _APP.parent / "lm19" / "safe_reset.py"
_RESET_OF_THE_WINDOW = "_reset_outputs_after_scan"
_RESET_OF_THE_SRK = "reset_requested"
# the parameters an order of outputs is handed over in
_ORDER_PARAMETERS = ("order", "reset_order")

# a scan of three points of an EL84 on one curve
POINTS = [{"ua": 150.0 + 50.0 * i, "ug1": -8.0, "ug2": 250.0, "ia": 36.0 + 6.0 * i,
           "ig2": 4.0, "uh": 6.3, "ih": 0.76, "series_id": 0} for i in range(3)]
MEASURED = {"s": 10.4, "r": 2.0, "k": 20.8, "points": []}


def test_the_order_itself() -> None:
    """The places below are compared with it. The screen of a pentode left on
    over an anode that is off takes the whole current of the tube."""
    place = {name: at for at, name in enumerate(ALL_OUTPUTS)}
    assert len(place) == len(ALL_OUTPUTS) == 5
    assert place["Ug2"] < place["Ug1"] < place["Ua"] < min(place["Uh"], place["Ih"])
    assert VOLTAGES_ON_THE_TUBE == ("Ug2", "Ua")


def _a_scan_to_its_end(window: Any) -> None:
    """S/R/K from the points of the scan: the reset comes with them."""
    window.lamp_combo.setCurrentText("EL84")
    window.run_labels.freeze()
    window._scan_run_ctx = window._run_ctx_for_finish()
    window._save_and_display_measurement = MagicMock()
    window.srk_measure_separately.setChecked(False)
    window._on_scan_finished([dict(point) for point in POINTS])


def _a_scan_whose_end_fails(window: Any) -> None:
    """An error of the program before the S/R/K of the scan has begun."""
    window.lamp_combo.setCurrentText("EL84")
    window.run_labels.freeze()
    window._scan_run_ctx = window._run_ctx_for_finish()
    window._take_the_scan = MagicMock(side_effect=LookupError("no such series"))
    window._on_scan_measurement = MagicMock()
    with pytest.raises(LookupError):
        window._on_scan_finished([dict(point) for point in POINTS])


def _a_preheat_stopped(window: Any) -> None:
    """Over an open port: without one nothing stands to be taken off."""
    window.conn_mgr._client = MagicMock()
    window._stop_preheat()


# (what ends, how, what the reset goes through)
WINDOW_PLACES: List[Tuple[str, Callable[[Any], None], Tuple[str, ...]]] = [
    ("a preheat stopped", _a_preheat_stopped, ALL_OUTPUTS),
    ("Health stops everything", lambda window: window._app_ctx.request_stop_all(),
     ALL_OUTPUTS),
    ("Health stops keeping the heater",
     lambda window: window._stop_for_health_keeping_the_heater(), HV_OUTPUTS),
    ("a scan that failed",
     lambda window: window._on_scan_failed("the reading is garbled"), HV_OUTPUTS),
    ("a scan that ended without a point",
     lambda window: window._on_scan_finished([]), HV_OUTPUTS),
    ("a scan whose end fails", _a_scan_whose_end_fails, HV_OUTPUTS),
]
SRK_PLACES: List[Tuple[str, Callable[[Any], None], Tuple[str, ...]]] = [
    ("a scan to its end, S/R/K from its points", _a_scan_to_its_end, HV_OUTPUTS),
    ("S/R/K measured", lambda window: window.srk._on_finished([dict(MEASURED)]),
     HV_OUTPUTS),
    ("S/R/K measured to no figures", lambda window: window.srk._on_finished(
        [dict(MEASURED, s=None, r=None, k=None)]), HV_OUTPUTS),
    ("S/R/K failed", lambda window: window.srk._on_failed("no answer"), HV_OUTPUTS),
    ("S/R/K stopped", lambda window: window.srk._on_stopped(), HV_OUTPUTS),
    ("S/R/K after a scan, stopped",
     lambda window: window.srk._on_after_scan_stopped(), HV_OUTPUTS),
]
PLACES = WINDOW_PLACES + SRK_PLACES


@pytest.fixture
def window(window: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    for name in ("question", "critical", "warning", "information"):
        monkeypatch.setattr(QMessageBox, name,
                            staticmethod(lambda *a, **k: QMessageBox.No))
    return window


def _trees() -> Iterator[Tuple[Path, ast.Module]]:
    for rel in _source_cache.files("app", "lm19"):
        yield _source_cache.PROGRAM / rel, _source_cache.tree(rel)


def _named(call: ast.Call) -> str:
    func = call.func
    if isinstance(func, ast.Attribute):
        return func.attr
    return func.id if isinstance(func, ast.Name) else ""


def _resets_asked_in_the_window() -> List[ast.Call]:
    return [node for path, tree in _trees() if path.is_relative_to(_APP)
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and _named(node) == _RESET_OF_THE_WINDOW]


def _resets_asked_by_the_srk() -> List[ast.Call]:
    return [node for path, tree in _trees() if path.is_relative_to(_APP)
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and _named(node) == "emit"
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == _RESET_OF_THE_SRK]


def _an_output(node: ast.AST) -> bool:
    """An output of the tester, by its letters or by a constant of them; or
    several at once (``*HEATER_OUTPUTS``)."""
    if isinstance(node, ast.Constant):
        return node.value in ALL_OUTPUTS
    starred = isinstance(node, ast.Starred)
    named = node.value if starred else node
    name = named.id if isinstance(named, ast.Name) else getattr(named, "attr", "")
    values = [getattr(module, name) for module in (protocol, safe_reset)
              if name.isupper() and hasattr(module, name)]
    return any(set(value if starred else (value,)) <= set(ALL_OUTPUTS) for value in values
               if isinstance(value, (tuple, list) if starred else str))


def _a_list_of_outputs(node: ast.AST) -> bool:
    """Two or more outputs of the tester written out one by one."""
    return (isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) >= 2
            and all(_an_output(element) for element in node.elts))


def _takes_an_order(function: ast.FunctionDef) -> bool:
    arguments = function.args
    return any(argument.arg in _ORDER_PARAMETERS
               for argument in arguments.args + arguments.kwonlyargs)


def _what_takes_an_order(trees: List[Tuple[Path, ast.Module]]) -> Set[str]:
    """The functions of the program an order of outputs is handed to, and
    the classes made with one."""
    names: Set[str] = set()
    for _path, tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                names |= {node.name for item in node.body
                          if isinstance(item, ast.FunctionDef)
                          and item.name == "__init__" and _takes_an_order(item)}
            elif (isinstance(node, ast.FunctionDef) and node.name != "__init__"
                  and _takes_an_order(node)):
                names.add(node.name)
    return names


def _orders_written_out(trees: List[Tuple[Path, ast.Module]]) -> List[str]:
    """Where an order of outputs is written out next to a reset: handed to
    what takes an order, or written inside it."""
    takes = _what_takes_an_order(trees)
    written: List[str] = []
    for path, tree in trees:
        if path == _OWNER_OF_THE_ORDER:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _named(node) in takes:
                handed = node.args + [keyword.value for keyword in node.keywords]
                if any(_a_list_of_outputs(argument) for argument in handed):
                    written.append(f"{path.name}:{node.lineno}")
            if isinstance(node, ast.FunctionDef) and _takes_an_order(node):
                written += [f"{path.name}:{inner.lineno}" for inner in ast.walk(node)
                            if _a_list_of_outputs(inner)]
    return written


@pytest.mark.parametrize("ends, how, goes_through", PLACES,
                         ids=[place[0] for place in PLACES])
def test_every_reset_goes_in_the_safe_order(window, ends, how, goes_through) -> None:
    asked: List[Tuple[str, ...]] = []
    window.scan_ctrl.reset_outputs = (
        lambda _client, heater, order=None: asked.append(outputs_to_reset(heater, order)))
    how(window)
    assert asked == [goes_through]


def test_every_place_of_the_window_is_checked() -> None:
    """The places are found in the code: a new one asks to be added."""
    assert len(_resets_asked_in_the_window()) == len(WINDOW_PLACES)
    # (every end of a measurement goes through one place, S/R/K taken from
    # the points of a scan through the other)
    assert len(_resets_asked_by_the_srk()) == 2


def test_no_reset_is_handed_an_order_written_out() -> None:
    """A list written out at a reset is a copy of the order that can go
    wrong by itself."""
    trees = list(_trees())
    assert {"zero_outputs", "outputs_to_reset", "nothing_reset", "ResetWorker",
            "reset_outputs"} <= _what_takes_an_order(trees)
    assert _orders_written_out(trees) == []


@pytest.mark.parametrize("code, written", [
    ("zero_outputs(port, bias, order=['Ug2', 'Ua'])", True),
    ("zero_outputs(port, bias, True, ('Ug2', 'Ug1', 'Ua'))", True),
    ("class W:\n    def __init__(self, order=None):\n"
     "        self.order = order or ['Ug2', 'Ug1', 'Ua']", True),
    ("zero_outputs(port, bias, order=[PARAM_UA, PARAM_UG2])", True),
    ("zero_outputs(port, bias, order=(OUTPUT_ANODE, safe_reset.OUTPUT_GRID))", True),
    ("zero_outputs(port, bias, order=[PARAM_UA, 'Ug2'])", True),
    ("zero_outputs(port, bias, order=[OUTPUT_ANODE, *HEATER_OUTPUTS])", True),
    ("zero_outputs(port, bias, order=queued)", False),
    ("zero_outputs(port, bias, order=HV_OUTPUTS)", False),
    ("zero_outputs(port, bias, order=['Ua'])", False),
    ("combo.addItems(['Ua', 'Ug1', 'Ug2'])", False),
], ids=["keyword", "positional", "a default inside", "constants",
        "constants of the reset", "the two mixed", "some of them at once", "a name", "an order that has one",
        "one output", "not a reset"])
def test_an_order_written_out_is_found(code, written) -> None:
    """The guard itself: what it is to find, and what it is to leave."""
    tree = ast.parse("def zero_outputs(port, bias, heater=True, order=None):\n"
                     "    pass\n" + code)
    assert bool(_orders_written_out([(Path("program.py"), tree)])) is written
