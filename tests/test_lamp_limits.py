"""Per-lamp limit chain: lamps.json → load_lamps → UI clamps.

Once the sync/extract tools copied ``uh_max``/``ih_max`` onto
the lamp cards but ``load_lamps`` never read them (dead per-lamp heater
protection), and TDSL's ``Vg2Max`` was parsed and dropped before ever
reaching a card. These tests pin the whole consumption chain.

Units contract (docs/CONFIG_REFERENCE.md): ``uh_max`` — V stored WITH the
sync tool's +10% headroom; ``ih_max`` — mA holding the TDSL NOMINAL heater
current, converted to A with the same +10% headroom by the loader;
``ug2_max`` — V. The device limit is always the hard ceiling.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

from lm19.config import (
    DEFAULT_LIMITS, IH_MAX_HEADROOM, _default_range, find_lamp, load_lamps,
)
from lm19.constants import (
    TOPOLOGY_PENTODE,
)


class TestLoaderReadsPerLampLimits:
    """Against the real shipped config — 6P18P is the user-maintained
    manual card (sync explicitly skips it), so its values are stable."""

    @pytest.fixture(scope="class")
    def lamps(self):
        return load_lamps()

    def test_6p18p_heater_caps_loaded(self, lamps):
        lamp = find_lamp(lamps, "6P18P")
        assert lamp is not None
        assert lamp.limits["uh_max"] == pytest.approx(6.9)
        # the card stores the 760 mA of the sheet -> 0.76 A * 1.1 headroom
        assert lamp.limits["ih_max"] == pytest.approx(0.76 * IH_MAX_HEADROOM)

    def test_caps_never_below_nominal(self, lamps):
        """Broken cards (seen: E182CC/ECC99 — 12.6 V heaters carrying
        uh_max=6.9) must be floored at nominal+headroom by the loader:
        a cap below the nominal would silently clamp the heater to
        under-voltage on lamp selection."""
        checked = 0
        for lamp in lamps:
            if lamp.uh > 0:
                assert lamp.limits["uh_max"] >= lamp.uh, lamp.tube_type
                checked += 1
            if lamp.ih > 0:
                assert lamp.limits["ih_max"] >= lamp.ih, lamp.tube_type
                checked += 1
        assert checked > 0, "no lamp with a nominal heater - vacuous config"


    def test_device_limit_is_hard_ceiling(self, lamps):
        dev = _device_limits()
        for lamp in lamps:
            assert lamp.limits["uh_max"] <= dev["uh_max"] + 1e-9, lamp.tube_type
            assert lamp.limits["ih_max"] <= dev["ih_max"] + 1e-9, lamp.tube_type
            assert lamp.limits["ug2_max"] <= dev["ug2_max"] + 1e-9, lamp.tube_type


class TestShippedCardsNeedNoFlooring:
    """The runtime floor is a safety net, not a licence to ship bad cards.

    ``test_caps_never_below_nominal`` asserts the POST-flooring result, so
    it passes on dirty data — the loader repairs it and logs a warning per
    lamp on every startup (seen in shipped data: E182CC/ECC99 carrying the
    6.3 V parallel-heater cap against a 12.6 V series nominal). These pins
    keep the shipped data clean at the source instead.
    """

    @staticmethod
    def _cards():
        raw = json.loads(
            (PROJECT_ROOT / "config" / "lamps.json").read_text("utf-8"))
        return raw["lamps"]

    def test_load_emits_no_flooring_warning(self, caplog):
        import logging
        caplog.set_level(logging.WARNING, logger="lm19.config")
        load_lamps()
        floored = [r.message for r in caplog.records if "flooring" in r.message]
        assert not floored, (
            "shipped cards need runtime repair: " + "; ".join(floored))

    def test_card_caps_declared_at_or_above_nominal(self):
        """Enumerated from the file itself — a hand-written list of lamps
        would reproduce exactly the blind spot that shipped the bad pair."""
        checked = 0
        for card in self._cards():
            nominal_uh = float(card.get("uh") or 0)
            nominal_ih = float(card.get("ih") or 0)
            if card.get("uh_max") is not None and nominal_uh > 0:
                assert float(card["uh_max"]) >= nominal_uh, (
                    f"{card['type']}: uh_max={card['uh_max']} < uh={nominal_uh}")
                checked += 1
            if card.get("ih_max") is not None and nominal_ih > 0:
                # Card unit is mA nominal; the loader adds the headroom.
                cap_a = float(card["ih_max"]) / 1000.0 * IH_MAX_HEADROOM
                assert cap_a >= nominal_ih, (
                    f"{card['type']}: ih_max={card['ih_max']}mA < ih={nominal_ih}A")
                checked += 1
        assert checked > 0, "no card declares a heater cap — vacuous pin"

    def test_limits_table_agrees_with_card_nominals(self):
        """config/lamp_limits.json feeds the sync tools — a stale cap there
        would be copied back onto the cards on the next sync run."""
        table = json.loads(
            (PROJECT_ROOT / "config" / "lamp_limits.json").read_text("utf-8")
        )["limits"]
        nominals = {c["type"]: float(c.get("uh") or 0) for c in self._cards()}
        checked = 0
        for name, entry in table.items():
            cap = entry.get("uh_max")
            nominal = nominals.get(name, 0.0)
            if cap is None or nominal <= 0:
                continue
            assert float(cap) >= nominal, (
                f"lamp_limits.json {name}: uh_max={cap} < card uh={nominal}")
            checked += 1
        assert checked > 0, "no limits entry matches a card — vacuous pin"


def _device_limits():
    from lm19.config import load_device_limits
    return load_device_limits()


class TestLoaderUg2Cap:
    """ug2_max consumption on a crafted config (no shipped lamp carries it
    yet — the sync tool writes it only on fresh syncs)."""

    @pytest.fixture()
    def crafted_root(self, tmp_path, monkeypatch):
        cfg = tmp_path / "config"
        cfg.mkdir()
        lamps = {"lamps": [{
            "type": "TL1", "topology": TOPOLOGY_PENTODE,
            "uh": 6.3, "ih": 0.0, "ug1": -8.0, "ua": 250.0, "ia": 48.0,
            "ug2": 250.0, "ig2": 5.0, "s": 11.3, "r": 38.0, "k": 19.5,
            "ug2_max": 250.0,
            "ranges": {
                "ua":  {"min": 50, "max": 300, "step": 10},
                "ug1": {"min": 0, "max": 12, "step": 1},
                "ug2": {"min": 100, "max": 300, "step": 10},
            },
        }, {
            "type": "TL2", "topology": TOPOLOGY_PENTODE,
            "uh": 6.3, "ih": 0.0, "ug1": -8.0, "ua": 250.0, "ia": 48.0,
            "ug2": 250.0, "ig2": 5.0, "s": 11.3, "r": 38.0, "k": 19.5,
            "uh_max": 99.0, "ug2_max": 500.0,       # over the device ceiling -> capped
            "ih_max": 820.0,         # mA nominal
        }, {
            "type": "BARE", "topology": TOPOLOGY_PENTODE,
            "uh": 6.3, "ih": 0.0, "ug1": -8.0, "ua": 250.0, "ia": 48.0,
            "ug2": 250.0, "ig2": 5.0, "s": 11.3, "r": 38.0, "k": 19.5,
        }]}
        (cfg / "lamps.json").write_text(
            json.dumps(lamps), encoding="utf-8")
        import lm19.config as config_mod
        monkeypatch.setattr(config_mod, "_resolve_paths", lambda: tmp_path)
        return tmp_path

    def test_ug2_cap_lands_in_limits_and_clamps_explicit_range(
            self, crafted_root):
        lamps = load_lamps()
        tl1 = find_lamp(lamps, "TL1")
        assert tl1.limits["ug2_max"] == pytest.approx(250.0)
        # the card's explicit ug2 range (max=300) must be clamped too
        assert tl1.ranges["ug2"].max == pytest.approx(250.0)

    def test_device_ceiling_and_ih_units(self, crafted_root):
        lamps = load_lamps()
        tl2 = find_lamp(lamps, "TL2")
        for name in ("uh_max", "ug2_max"):
            assert tl2.limits[name] == pytest.approx(DEFAULT_LIMITS[name])
        assert tl2.limits["ih_max"] == pytest.approx(
            0.82 * IH_MAX_HEADROOM)   # mA -> A + headroom

    def test_a_card_without_a_cap_keeps_the_device_limit(self, crafted_root):
        bare = find_lamp(load_lamps(), "BARE")
        for name in ("uh_max", "ih_max", "ug2_max"):
            assert bare.limits[name] == pytest.approx(DEFAULT_LIMITS[name])


class TestTheRangeACardGivesNone:
    """A range the card does not give is taken around its point."""

    @pytest.fixture(scope="class")
    def lamps(self):
        return load_lamps()

    def test_every_range_is_one(self, lamps):
        """A point above the reach of the instrument (a 6L6G is specified at
        350 V) left a range of one voltage, and a scan of one column of
        points."""
        for lamp in lamps:
            for name, device in (("ua", "ua_max"), ("ug1", "ug1_max"), ("ug2", "ug2_max")):
                low, high = lamp.ranges[name].min, lamp.ranges[name].max
                assert 0.0 <= low < high <= lamp.limits[device], (lamp.tube_type, name)
                # ... with room for a curve
                assert high - low >= lamp.ranges[name].step * 5, (lamp.tube_type, name)

    def test_the_point_of_the_card_is_in_it(self, lamps):
        beyond = []
        for lamp in lamps:
            for name, point in (("ua", lamp.ua), ("ug1", abs(lamp.ug1)), ("ug2", lamp.ug2)):
                held = lamp.ranges[name].min <= point <= lamp.ranges[name].max
                if point <= lamp.limits[f"{name}_max"]:
                    assert held, (lamp.tube_type, name)
                else:
                    beyond.append((lamp.tube_type, name))
        assert beyond == [("6L6G", "ua")]

    def test_a_card_may_give_one_of_the_three(self, lamps):
        """The screen of a 6P1P ends at what its sheet prints; the anode and
        the grid are taken around the point, as for any other tube."""
        given = [(lamp.tube_type, lamp.ranges["ug2"].max) for lamp in lamps
                 if not lamp.is_triode
                 and lamp.ranges["ug2"].max != min(
                     lamp.ug2 + 50.0, lamp.limits["ug2_max"])]
        assert ("6P1P", 250.0) in given and len(given) >= 2
        for lamp in lamps:
            assert set(lamp.ranges) == {"ua", "ug1", "ug2"}, lamp.tube_type

    @pytest.mark.parametrize("center, low, high", [
        (200.0, 150.0, 250.0),      # to both sides
        (20.0, 0.0, 70.0),          # not below zero
        (285.0, 235.0, 300.0),      # cut by the instrument
        (300.0, 250.0, 300.0),
        (350.0, 250.0, 300.0),      # beyond it: the top of its reach
    ])
    def test_its_ends(self, center, low, high):
        got = _default_range(center, 300.0, 10.0, 50.0)
        assert (got.min, got.max, got.step) == (low, high, 10.0)


class TestExtractLampsAllowsUg2Max:
    """extract_lamps must copy ug2_max from lamp_limits.json onto the card
    (the allowed-list silently dropped it before)."""

    def test_apply_limits_passes_ug2_max(self):
        script = PROJECT_ROOT / "tools" / "extract_lamps.py"
        spec = importlib.util.spec_from_file_location(
            "extract_lamps_under_test", script)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        lamps = [{"type": "EL84"}]
        mod._apply_limits(lamps, {"EL84": {"ug2_max": 300.0,
                                           "source": "TDSL"}})
        assert lamps[0].get("ug2_max") == 300.0
        assert "source" not in lamps[0]   # non-allowed keys stay filtered
