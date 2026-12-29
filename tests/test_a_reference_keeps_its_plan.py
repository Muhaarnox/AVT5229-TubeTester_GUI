"""A reference of Health is kept with the plan it was taken by.

The plan went into the file by a list of its keys made for an older plan: the
steps of the voltages, the points and the repeats of today's have other names,
and every one of them came out ``null``. And a reference that could not be
written - its folder on a drive that is not there - fell through to the box of
an unexpected error, with nothing said of what was lost.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterator, List

import pytest

from app.health_tab import HealthTab
from i18n_setup import t
from lm19 import health_refs
from lm19.config import find_lamp, load_lamps
from lm19.label_formats import when_text
from tests._health_rig import run_the_plan, tab_of_the_card

TUBE, LAMP = "EL84", "L1"


def _leaves(data: Dict) -> Iterator[object]:
    for value in data.values():
        if isinstance(value, dict):
            yield from _leaves(value)
        else:
            yield value


@pytest.fixture
def tab(stores: Path, told: List[tuple]) -> HealthTab:
    return tab_of_the_card(find_lamp(load_lamps(), TUBE))


def _plan_of(tab: HealthTab) -> Dict[str, Any]:
    return tab.plan.measurement_plan(find_lamp(load_lamps(), TUBE), tab.lamp_panel.anode())


@pytest.fixture
def measured(tab: HealthTab, no_waiting: None) -> Dict[str, Any]:
    """A test of the plan that stands on the tab, on the fake tester."""
    tab.plan.delta_ua.setValue(17.0)
    tab.plan.repeats.setValue(4)
    return run_the_plan(find_lamp(load_lamps(), TUBE), _plan_of(tab))


class TestAReferenceKeepsItsPlan:

    def test_in_both_files(self, tab: HealthTab, stores: Path, measured: Dict[str, Any]) -> None:
        """The baseline of the lamp is written when its first test ends, the
        reference of the type by its button."""
        plan = _plan_of(tab)
        tab.run._on_finished(measured)
        tab.references.save_btn.click()
        refs = stores / "config" / "health_refs"
        files = [refs / "personal" / TUBE / f"{LAMP}.json", *(refs / "type" / TUBE).glob("*.json")]
        assert len(files) == 2
        for path in files:
            kept = json.loads(path.read_text(encoding="utf-8"))["measurement_plan"]
            assert kept == json.loads(json.dumps(measured["measurement_plan"])), path.name
            assert kept["srk"]["delta_ua"] == 17.0 and kept["srk"]["repeats"] == 4
            # every key of the plan of the tab, and a value under each
            for part, values in plan.items():
                if isinstance(values, dict):
                    assert set(values) <= set(kept[part]), part
                assert part in kept
            assert all(value is not None for value in _leaves(kept))

    def test_with_the_day_of_its_test(self, tab: HealthTab, stores: Path, measured: Dict[str, Any]) -> None:
        """Made of a test of March it said "measured today"."""
        in_march = "2026-03-05T10:20:30"
        tab.run._on_finished({**measured, "timestamp": in_march})
        tab.references.save_btn.click()
        assert [ref["timestamp"] for ref in health_refs.list_type_refs(TUBE)] == [in_march]
        assert when_text(in_march) in tab.references.type_ref_combo.currentText()

    def test_a_test_without_a_plan_has_none(self, tab: HealthTab, stores: Path,
                                            measured: Dict[str, Any]) -> None:
        tab.run._on_finished({**measured, "measurement_plan": None})
        assert health_refs.load_personal_baseline(TUBE, LAMP)["measurement_plan"] == {}


class TestAReferenceThatCannotBeWritten:

    @pytest.fixture
    def error(self, monkeypatch: pytest.MonkeyPatch) -> str:
        """The folder of the references is on a drive that is not there."""
        def write(path: Path, _data: Dict) -> None:
            raise FileNotFoundError(f"no such drive: {path.name}")
        monkeypatch.setattr(health_refs, "write_json", write)
        return "no such drive"

    def test_by_the_end_of_a_test(self, tab: HealthTab, told: List[tuple],
                                  measured: Dict[str, Any], error: str) -> None:
        tab.run._on_finished(measured)
        assert told == [("warning", t("health.Reference_not_saved", error=f"{error}: {LAMP}.json"))]
        assert tab.result.measurement == measured

    def test_by_the_button(self, tab: HealthTab, told: List[tuple],
                           measured: Dict[str, Any], error: str) -> None:
        tab.run._on_finished(measured)
        told.clear()
        tab.references.save_btn.click()
        (kind, text), = told                # ... and "saved" is not said after it
        assert kind == "warning" and error in text

    def test_by_the_choice_of_the_active_one(
            self, tab: HealthTab, told: List[tuple], measured: Dict[str, Any],
            monkeypatch: pytest.MonkeyPatch) -> None:
        tab.run._on_finished(measured)
        tab.references.save_btn.click()
        told.clear()

        def write(_path: Path, _data: Dict) -> None:
            raise PermissionError("read only")
        monkeypatch.setattr(health_refs, "write_json", write)
        tab.references.set_active_btn.setEnabled(True)
        tab.references.set_active_btn.click()
        assert told == [("warning", t("health.Reference_not_saved", error="read only"))]
