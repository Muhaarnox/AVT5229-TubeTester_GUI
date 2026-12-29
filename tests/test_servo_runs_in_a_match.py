"""What is compared of two tubes is taken at one operating point.

A test with the bias servo gives S and R at the current the servo brought the
tube to; one at the plan bias gives them there. Matched for one common bias,
the slope of the one stood beside the slope of the other: a tube tested both
ways was several per cent off itself, and further than a stronger one. And two
servo runs brought to different currents were compared as if they were at one.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from i18n_setup import t
from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED
from lm19.tube_matching import (
    MATCHING_PROTOCOL_INDIVIDUAL,
    MATCHING_PROTOCOL_SHARED,
    MATCHING_PROTOCOL_STRICT,
    match_tubes,
)
from tests._tubes_to_match import (
    IA_MA,
    R_KOHM,
    S_MA_V,
    certificate,
    groups,
    health_record,
    health_tab,
    match_all,
    said_of,
    saved_rows,
    summary,
)

pytestmark = pytest.mark.usefixtures("qapp")

SHARED, INDIVIDUAL, STRICT = (
    MATCHING_PROTOCOL_SHARED, MATCHING_PROTOCOL_INDIVIDUAL, MATCHING_PROTOCOL_STRICT)


def _at_the_plan_bias(lamp: str, k: float, day: int, mode: str = TOPOLOGY_PENTODE) -> Dict:
    """A tube that draws ``k`` times as much as the one of the sheet: at one
    bias its slope goes the same way, and its anode resistance the other."""
    return health_record(lamp, IA_MA * k, S_MA_V * k, R_KOHM / k, day=day, mode=mode)


def _with_the_servo(lamp: str, k: float, day: int, *, target: float = IA_MA,
                    mode: str = TOPOLOGY_PENTODE, **more: Any) -> Dict:
    """The same tube brought to ``target`` mA by its bias. The current goes as
    the square of the drive, the slope as its root; S x R of a triode stays,
    and the resistance of a pentode goes against the current."""
    lift = target / (IA_MA * k)
    s = S_MA_V * k * lift ** 0.5
    r = (R_KOHM / k) / (lift if mode == TOPOLOGY_PENTODE else lift ** 0.5)
    return health_record(lamp, target, s, r, day=day, mode=mode, servo=target,
                         ia_plan=IA_MA * k, **more)


def _delta(one: Dict, other: Dict, protocol: str, **settings: Any) -> Optional[float]:
    result = match_tubes([one, other], protocol=protocol,
                         weights={"ia": 0.4, "s": 0.3, "r": 0.3}, **settings)
    return result.groups[0].delta if result.groups else None


class TestOneTubeTestedBothWays:

    @pytest.mark.parametrize("mode", [
        TOPOLOGY_PENTODE, TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED])
    @pytest.mark.parametrize("k", [0.6, 0.8, 1.25])
    def test_under_one_common_bias_it_is_one_tube(self, k: float, mode: str) -> None:
        assert _delta(_at_the_plan_bias("L1", k, 1, mode), _with_the_servo("L1b", k, 2, mode=mode),
                      SHARED) == pytest.approx(0.0, abs=0.01)

    def _box(self) -> List[Dict]:
        """L2 is the tube of L1, brought by the servo; L3 is stronger by a
        twentieth -- and by the slopes as they were read it was the nearer."""
        return [_at_the_plan_bias("L1", 0.80, 1), _with_the_servo("L2", 0.80, 2),
                _at_the_plan_bias("L3", 0.84, 3)]

    def test_it_is_paired_with_itself_and_the_recalculation_is_told(
            self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        tab = health_tab(self._box(), monkeypatch, health_matching_protocol=SHARED)
        match_all(tab)
        assert groups(tab) == [["L1", "L2"]]
        # the figures of the plan bias, as those of its twin
        line, = [line for line in summary(tab).splitlines() if line.strip().startswith("L2")]
        assert f"Ia:{IA_MA * 0.8:.1f}" in line and f"S:{S_MA_V * 0.8:.2f}" in line
        assert t("health.match_Brought") in line
        rows = {row["Lamp ID"]: row for row in saved_rows(tab, tmp_path, monkeypatch)}
        assert rows["L2"]["Note"] == t("health.match_Brought") and rows["L1"]["Note"] == ""
        text = certificate(tab, monkeypatch)
        assert t("report.Cert_brought", lamps="L2") in text
        # the sentence of a pool taken at the reference current is not of it
        assert "not its own" not in text
        tab.close()

    @pytest.mark.parametrize("protocol", [STRICT, INDIVIDUAL])
    def test_servo_runs_matched_as_such_are_left_as_they_were_read(
            self, protocol: str, monkeypatch: pytest.MonkeyPatch) -> None:
        tab = health_tab([_with_the_servo("L1", 0.8, 1), _with_the_servo("L2", 0.84, 2)],
                         monkeypatch, health_matching_protocol=protocol)
        match_all(tab)
        assert groups(tab) == [["L1", "L2"]]
        assert f"S:{S_MA_V * 0.8 ** 0.5:.2f}" in summary(tab)
        assert t("health.match_Brought") not in summary(tab)
        tab.close()


class TestServoRunsBroughtToDifferentCurrents:

    # one tube by two references: its own baseline of 36 mA, the 48 of the sheet
    ONE = _with_the_servo("L1", 0.8, 1)
    OTHER = _with_the_servo("L2", 0.8, 2, target=36.0)

    @pytest.mark.parametrize("protocol", [STRICT, INDIVIDUAL])
    def test_they_are_not_compared_and_the_currents_are_named(
            self, protocol: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        tab = health_tab([self.ONE, self.OTHER], monkeypatch, health_matching_protocol=protocol)
        match_all(tab)
        assert groups(tab) == []
        why = t("health.match_Why_other_target", currents="36, 48")
        assert why in summary(tab)
        assert {row["Note"] for row in saved_rows(tab, tmp_path, monkeypatch)} == {why}
        tab.close()

    def test_with_others_of_its_current_each_finds_its_own(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        entries = [self.ONE, self.OTHER, _with_the_servo("L3", 0.9, 3),
                   _with_the_servo("L4", 0.9, 4, target=36.0),
                   _with_the_servo("L5", 0.8, 5, target=60.0)]
        tab = health_tab(entries, monkeypatch)
        match_all(tab)
        assert sorted(groups(tab)) == [["L1", "L3"], ["L2", "L4"]]
        assert "36, 48, 60" in said_of("L5", summary(tab))
        tab.close()

    def test_under_one_common_bias_the_two_are_one_tube(self) -> None:
        """What the servo did is undone: both are taken at the plan bias."""
        assert _delta(self.ONE, self.OTHER, SHARED) == pytest.approx(0.0, abs=0.01)

    @pytest.mark.parametrize("target, compared", [(48.3, True), (50.5, False)])
    def test_one_reference_a_little_off_is_one(self, target: float, compared: bool) -> None:
        other = _with_the_servo("L2", 0.8, 2, target=target)
        assert (_delta(self.ONE, other, STRICT) is not None) is compared

    @pytest.mark.parametrize("reached, compared", [(47.0, True), (40.0, False)])
    def test_a_record_that_does_not_keep_the_reference_is_told_by_its_current(
            self, reached: float, compared: bool) -> None:
        """The servo is content within a per cent or two of what it seeks."""
        other = _with_the_servo("L2", 0.8, 2, target=reached)
        del other["health"]["bias_servo"]["ref_ia"]
        assert (_delta(self.ONE, other, STRICT) is not None) is compared

    def test_a_screen_on_the_anode_takes_its_share_of_one_reference(self) -> None:
        """The servo watches the anode alone and is given the anode's share of
        the reference, another for every tube: 34 mA of the two together."""
        entries = []
        for day, (lamp, ig2) in enumerate((("L1", 4.0), ("L2", 6.5)), start=1):
            sought = 34.0 * 30.0 / (30.0 + ig2)
            entry = _with_the_servo(lamp, 0.7, day, target=sought, mode=TOPOLOGY_TRIODE_CONNECTED,
                                    cathode_current=True)
            entry["measurement_points"] = [{"step": "op", "ia": 30.0, "ig2": ig2}]
            entries.append(entry)
        gap = abs(entries[0]["health"]["bias_servo"]["ref_ia"]
                  - entries[1]["health"]["bias_servo"]["ref_ia"])
        assert gap > 0.05 * 34.0
        assert _delta(*entries, STRICT) is not None
