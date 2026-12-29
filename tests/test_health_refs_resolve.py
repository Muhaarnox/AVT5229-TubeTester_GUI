"""Tests for health reference resolution and payload construction.

Covers ``lm19.health_refs.resolve_reference`` and
``build_reference_from_measurement`` — pure helpers used by
``HealthTab`` for reference lookup and persistence.
"""


import pytest

from lm19 import health_refs
import app.health_references as health_references
from lm19.health_refs import REFERENCE_SOURCE_DATASHEET, resolve_reference as _resolve_reference
from lm19.health_refs import build_reference_from_measurement as _build_reference_from_measurement
from lm19.config import load_lamps
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
)
from tests._health_rig import health_lamp, make_health_tab


# ---------------------------------------------------------------------------
# Tests: _resolve_reference
# ---------------------------------------------------------------------------

class TestResolveReferenceDatasheet:
    def test_datasheet_mode_pentode(self):
        lamp = health_lamp(TOPOLOGY_PENTODE)
        ref = _resolve_reference(REFERENCE_SOURCE_DATASHEET, "EL84", "L1", None, lamp)
        assert ref["source"] == REFERENCE_SOURCE_DATASHEET
        assert ref["reference"]["ia"] == 48.0
        assert ref["reference"]["s"] == 11.0
        assert ref["reference"]["r"] == 40.0
        # the K a card gives a pentode is µg1g2, not S x R of its anode
        assert ref["reference"]["mu_g1g2"] == 19.0
        assert ref["reference"]["k"] is None
        assert ref["reference"]["rh"] == pytest.approx(6.3 / 0.76)
        assert ref["reference"]["screen_ratio"] == pytest.approx(5.5 / 48.0)

    def test_datasheet_mode_triode(self):
        lamp = health_lamp(TOPOLOGY_TRIODE)
        ref = _resolve_reference(REFERENCE_SOURCE_DATASHEET, "EL84", "L1", None, lamp)
        assert ref["source"] == REFERENCE_SOURCE_DATASHEET
        # a triode's K is its µ: S x R, compared as K
        assert ref["reference"]["k"] == lamp.k
        assert ref["reference"]["mu_g1g2"] is None
        assert ref["reference"]["screen_ratio"] == pytest.approx(0.0)  # ig2=0, ia=48 → 0/48
        assert ref["reference"]["rh"] == pytest.approx(6.3 / 0.76)

    def test_datasheet_triode_zero_ia(self):
        lamp = health_lamp(TOPOLOGY_TRIODE)
        lamp.ia = 0.0
        ref = _resolve_reference(REFERENCE_SOURCE_DATASHEET, "EL84", "L1", None, lamp)
        assert ref["reference"]["screen_ratio"] is None

    def test_datasheet_zero_ih(self):
        lamp = health_lamp(TOPOLOGY_PENTODE)
        lamp.ih = 0.0
        ref = _resolve_reference(REFERENCE_SOURCE_DATASHEET, "EL84", "L1", None, lamp)
        assert ref["reference"]["rh"] is None


class TestResolveReferencePersonal:
    def test_personal_found(self):
        baseline = {
            "tube_type": "EL84", "lamp_id": "L1",
            "reference": {"ia": 47.0, "s": 10.5},
            "source": "measured",
        }
        health_refs.save_personal_baseline("EL84", "L1", baseline)
        lamp = health_lamp()
        ref = _resolve_reference("personal", "EL84", "L1", None, lamp)
        assert ref["reference"]["ia"] == 47.0
        assert ref["source"] == "measured"

    def test_personal_not_found_falls_back_to_type(self):
        type_ref = {
            "id": "batch1", "active": True,
            "reference": {"ia": 46.0, "s": 10.2},
        }
        health_refs.save_type_ref("EL84", "batch1", type_ref)
        lamp = health_lamp()
        ref = _resolve_reference("personal", "EL84", "L1", None, lamp)
        assert ref["id"] == "batch1"
        assert ref["reference"]["ia"] == 46.0

    def test_personal_and_type_both_missing_falls_to_datasheet(self):
        lamp = health_lamp()
        ref = _resolve_reference("personal", "EL84", "L1", None, lamp)
        assert ref["source"] == REFERENCE_SOURCE_DATASHEET


class TestResolveReferenceType:
    def test_type_by_ref_id(self):
        ref_data = {
            "id": "specific_ref", "active": False,
            "reference": {"ia": 49.0, "s": 11.5},
        }
        health_refs.save_type_ref("EL84", "specific_ref", ref_data)
        lamp = health_lamp()
        ref = _resolve_reference("type", "EL84", "L1", "specific_ref", lamp)
        assert ref["id"] == "specific_ref"
        assert ref["reference"]["ia"] == 49.0

    def test_type_active_ref_when_no_ref_id(self):
        health_refs.save_type_ref("EL84", "a", {"id": "a", "active": True, "reference": {"ia": 50.0}})
        health_refs.save_type_ref("EL84", "b", {"id": "b", "active": False, "reference": {"ia": 51.0}})
        lamp = health_lamp()
        ref = _resolve_reference("type", "EL84", "L1", None, lamp)
        assert ref["id"] == "a"

    def test_type_median_when_no_active(self):
        health_refs.save_type_ref("EL84", "r1", {
            "id": "r1", "active": False, "timestamp": "2026-01-01",
            "reference": {"ia": 45.0, "s": 10.0, "r": 38.0},
        })
        health_refs.save_type_ref("EL84", "r2", {
            "id": "r2", "active": False, "timestamp": "2026-01-02",
            "reference": {"ia": 47.0, "s": 11.0, "r": 42.0},
        })
        health_refs.save_type_ref("EL84", "r3", {
            "id": "r3", "active": False, "timestamp": "2026-01-03",
            "reference": {"ia": 50.0, "s": 12.0, "r": 40.0},
        })
        lamp = health_lamp()
        ref = _resolve_reference("type", "EL84", "L1", None, lamp)
        assert ref["source"] == "type_median"
        assert ref["reference"]["ia"] == pytest.approx(47.0)
        assert ref["reference"]["s"] == pytest.approx(11.0)
        assert ref["reference"]["r"] == pytest.approx(40.0)

    def test_type_median_skips_non_numeric(self):
        health_refs.save_type_ref("EL84", "r1", {
            "id": "r1", "active": False, "timestamp": "2026-01-01",
            "reference": {"ia": 45.0, "s": None},
        })
        health_refs.save_type_ref("EL84", "r2", {
            "id": "r2", "active": False, "timestamp": "2026-01-02",
            "reference": {"ia": 50.0, "s": 10.0},
        })
        health_refs.save_type_ref("EL84", "r3", {
            "id": "r3", "active": False, "timestamp": "2026-01-03",
            "reference": {"ia": 48.0, "s": 11.0},
        })
        lamp = health_lamp()
        ref = _resolve_reference("type", "EL84", "L1", None, lamp)
        assert ref["source"] == "type_median"
        # median of [45, 48, 50] = 48; s has only 2 numeric [10, 11]: the middle of the two
        assert ref["reference"]["ia"] == pytest.approx(48.0)
        assert ref["reference"]["s"] == pytest.approx(10.5)
        assert "k" not in ref["reference"]

    def test_type_empty_falls_to_datasheet(self):
        lamp = health_lamp()
        ref = _resolve_reference("type", "EL84", "L1", None, lamp)
        assert ref["source"] == REFERENCE_SOURCE_DATASHEET

    def test_type_ref_id_not_found_tries_active(self):
        health_refs.save_type_ref("EL84", "real", {
            "id": "real", "active": True,
            "reference": {"ia": 48.0},
        })
        lamp = health_lamp()
        ref = _resolve_reference("type", "EL84", "L1", "nonexistent", lamp)
        assert ref["id"] == "real"


# ---------------------------------------------------------------------------
# Tests: _build_reference_from_measurement
# ---------------------------------------------------------------------------

class TestBuildReferenceFromMeasurement:
    def test_full_measurement(self):
        measurement = {
            "health": {
                "raw": {"ia_op": 47.5},
                "metrics": {"emission_ratio": 0.82},
            },
            "srk": {"s": 10.8, "r": 38.5, "k": 18.0},
        }
        ref = _build_reference_from_measurement(measurement)
        assert ref["ia"] == pytest.approx(47.5)
        assert ref["s"] == pytest.approx(10.8)
        assert ref["r"] == pytest.approx(38.5)
        assert ref["k"] == pytest.approx(18.0)
        assert ref["emission_ratio"] == pytest.approx(0.82)

    def test_empty_measurement(self):
        ref = _build_reference_from_measurement({})
        assert ref["ia"] is None
        assert ref["s"] is None
        assert ref["r"] is None
        assert ref["k"] is None
        assert ref["emission_ratio"] is None

    def test_partial_measurement_no_srk(self):
        measurement = {
            "health": {
                "raw": {"ia_op": 45.0},
                "metrics": {},
            },
        }
        ref = _build_reference_from_measurement(measurement)
        assert ref["ia"] == pytest.approx(45.0)
        assert ref["s"] is None
        assert ref["emission_ratio"] is None

    def test_measurement_with_none_health(self):
        measurement = {"health": None, "srk": None}
        ref = _build_reference_from_measurement(measurement)
        assert ref["ia"] is None
        assert ref["s"] is None

    def test_measurement_srk_only(self):
        measurement = {"srk": {"s": 12.0, "r": 42.0, "k": 20.0}}
        ref = _build_reference_from_measurement(measurement)
        assert ref["ia"] is None
        assert ref["s"] == pytest.approx(12.0)
        assert ref["r"] == pytest.approx(42.0)
        assert ref["k"] == pytest.approx(20.0)
        assert ref["emission_ratio"] is None


class TestTheListOfTypeReferences:
    """It is of one of the three modes: in the others nothing is chosen from
    it, and nothing is made active."""

    @pytest.mark.parametrize("mode, open_", [
        (health_refs.REFERENCE_KIND_DATASHEET, False),
        (health_refs.REFERENCE_KIND_TYPE, True),
        (health_refs.REFERENCE_KIND_PERSONAL, False)])
    def test_is_open_in_its_mode_alone(self, qtbot, monkeypatch, mode: str, open_: bool) -> None:
        monkeypatch.setattr(health_references, "list_type_refs", lambda _tube: [{"id": "one", "label": "one"}])
        tab = make_health_tab(lamps=load_lamps(), tube_type="EL84")
        qtbot.addWidget(tab)
        modes = [tab.references.mode_combo.itemData(i) for i in range(tab.references.mode_combo.count())]
        assert sorted(modes) == sorted((health_refs.REFERENCE_KIND_DATASHEET,
                                        health_refs.REFERENCE_KIND_TYPE,
                                        health_refs.REFERENCE_KIND_PERSONAL))
        # from a mode that is not the one asked about, so that the slot runs
        tab.references.mode_combo.setCurrentIndex((modes.index(mode) + 1) % len(modes))
        tab.references.mode_combo.setCurrentIndex(modes.index(mode))
        assert {one.isEnabled() for one in (
            tab.references.type_ref_combo, tab.references.set_active_btn, tab.references.delete_btn)} == {open_}
        tab.references.reload_type_refs(tab.tube_combo.currentText())
        assert tab.references.type_ref_combo.isEnabled() == open_


class TestAskingMakesNoFolder:
    """Choosing a tube on the Health tab asks for its references. Every type
    ever chosen left two empty folders in the configuration."""

    def test_a_tube_without_references_leaves_no_trace(self, stores):
        assert health_refs.list_type_refs("PCC84") == []
        assert health_refs.get_active_type_ref("PCC84") is None
        assert health_refs.load_type_ref("PCC84", "one") is None
        assert health_refs.load_personal_baseline("PCC84", "L1") is None
        health_refs.set_active_type_ref("PCC84", "one")
        assert [p.name for p in stores.rglob("*") if "PCC84" in str(p)] == []

    def test_saving_one_makes_it(self):
        health_refs.save_type_ref("PCC84", "one", {"ia": 12.0})
        health_refs.save_personal_baseline("PCC84", "L1", {"ia": 11.0})
        assert [ref["ia"] for ref in health_refs.list_type_refs("PCC84")] == [12.0]
        assert health_refs.load_personal_baseline("PCC84", "L1") == {"ia": 11.0}
