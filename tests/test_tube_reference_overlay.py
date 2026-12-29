"""The user's scans laid over the reference model: reading the files,
which scans may be drawn together, the model drawn under them and the
readings against the tester card and the model.

The scans are written into a temporary store from the reference Koren
model of EL84 itself (scaled where a scan should read low), so the
expected currents come from the model, not from the code under test.
"""
from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pytest

from lm19.config import LampNominal
from lm19.constants import (
    MODEL_TYPE_KOREN,
    MODEL_TYPE_REEFMAN,
    SCREEN_ON_ANODE_TOLERANCE_V,
    SRK_METHOD_COMPUTED,
    SRK_METHOD_NONE,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.reefman import load_reefman_model
from lm19.tube_model_base import ScreenOnAnodeModel
from lm19.tube_reference import ScanFile, TubeRecord, build_records
from lm19.tube_reference_overlay import (
    CURVE_MIN_POINTS,
    JOIN_FULL,
    JOIN_OTHER_MODE,
    JOIN_OTHER_OFFSET,
    JOIN_OTHER_SCREEN,
    JOIN_UNREADABLE,
    MEASURED_DIFFERENCE_REL,
    OVERLAY_MAX,
    SAME_SCREEN_REL,
    card_reading,
    join_refusal,
    marked,
    overlay_level_names,
    overlay_levels,
    overlay_model,
    point_on_curves,
    read_scan,
    read_user_scans,
    UserScan,
    scan_curves,
    scan_reading,
)
from lm19.tube_sim import load_model
from tests._tube_fixtures import COUNTS, lamp, world_catalogue, world_lamps

MODEL = load_model("EL84")
CARD_UA, CARD_UG1, CARD_UG2 = 250.0, -7.3, 250.0
LEVELS = (-5.3, -7.3, -9.3)
PLATES = tuple(float(v) for v in range(50, 301, 25))
TIED = LampNominal(ua=250.0, ug1=-9.2, ug2=0.0, ia=34.0, ig2=0.0, s=11.0, r=2.0, k=20.0)


def _points(scale: float = 1.0, screens: Sequence[float] = (CARD_UG2,),
            levels: Sequence[float] = LEVELS, offset: Optional[float] = None) -> List[Dict]:
    points = []
    for screen in screens:
        for ug1 in levels:
            for ua in PLATES:
                ug2 = ua + offset if offset is not None else screen
                points.append({"ua": ua, "ug1": ug1, "ug2": ug2,
                               "ia": scale * MODEL.ia(ua, ug1, ug2),
                               "ig2": scale * MODEL.ig2(ua, ug1, ug2)})
    return points


def _write(folder: Path, name: str, *, mode: str = TOPOLOGY_PENTODE,
           points: Optional[List[Dict]] = None, srk: Optional[Dict] = None,
           method: Optional[str] = SRK_METHOD_COMPUTED, raw: Optional[str] = None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    if raw is not None:
        path.write_text(raw, encoding="utf-8")
        return path
    data = {"tube_type": "EL84", "lamp_id": name.split("__")[0], "topology": TOPOLOGY_PENTODE,
            "scan": {"ug2_mode": mode}, "points": points if points is not None else _points()}
    if srk is not None:
        data["srk"] = srk
    if method is not None:
        data["srk_method"] = method
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _file(path: Path) -> ScanFile:
    return ScanFile(path, path.stem.split("__")[0], "", "")


@pytest.fixture()
def store(stores) -> Path:
    return stores / "measurements" / "EL84"


def _record(tied: Optional[LampNominal] = TIED) -> TubeRecord:
    lamps = [lamp("EL84", socket="B", tied=tied)] + [x for x in world_lamps() if x.tube_type != "EL84"]
    return {r.key: r for r in build_records(lamps, world_catalogue(), dict(COUNTS))}["EL84"]


class TestReadScan:
    def test_a_pentode_scan_is_read_at_the_screen_nearest_the_card(self, store):
        path = _write(store, "L1__2026-08-01T10_00_00__a.json",
                      points=_points(screens=(200.0, CARD_UG2)))
        scan = read_scan(_file(path), CARD_UG2)
        assert scan.mode == TOPOLOGY_PENTODE and scan.problem is None
        assert scan.screen == pytest.approx(CARD_UG2) and scan.offset is None
        assert {p["ug2"] for p in scan.points} == {CARD_UG2}
        assert len(scan.points) == len(LEVELS) * len(PLATES)

    def test_a_scan_with_the_screen_on_the_anode_keeps_its_offset(self, store):
        path = _write(store, "L1__2026-08-01T10_00_00__a.json", mode=TOPOLOGY_TRIODE_CONNECTED,
                      points=_points(offset=5.0))
        scan = read_scan(_file(path), CARD_UG2)
        assert scan.mode == TOPOLOGY_TRIODE_CONNECTED
        assert scan.offset == pytest.approx(5.0) and scan.screen is None
        assert len(scan.points) == len(LEVELS) * len(PLATES)

    def test_a_triode_scan_has_no_screen(self, store):
        points = [{"ua": p["ua"], "ug1": p["ug1"], "ia": p["ia"]} for p in _points()]
        path = _write(store, "L1__2026-08-01T10_00_00__a.json", mode=TOPOLOGY_TRIODE,
                      points=points)
        scan = read_scan(_file(path), 0.0)
        assert scan.mode == TOPOLOGY_TRIODE and scan.screen is None and scan.offset is None

    def test_the_files_srk_and_its_method(self, store):
        path = _write(store, "L1__x.json", srk={"s": 11.5, "r": 36, "k": 0}, method=None)
        scan = read_scan(_file(path), CARD_UG2)
        assert scan.srk == {"s": 11.5, "r": 36.0}      # a zero is "not given"
        assert scan.srk_method == SRK_METHOD_NONE
        assert read_scan(_file(_write(store, "L2__x.json")), CARD_UG2).srk is None

    @pytest.mark.parametrize("raw", ["not json", "[1, 2]", '{"points": []}',
                                     '{"points": [{"ua": 1, "ug1": -1}]}',
                                     '{"points": [{"ua": 1, "ug1": -1, "ia": null}]}'])
    def test_a_file_that_cannot_be_read_says_why(self, store, raw, caplog):
        path = _write(store, "L1__x.json", raw=raw)
        with caplog.at_level(logging.WARNING, logger="lm19.tube_reference_overlay"):
            scan = read_scan(_file(path), CARD_UG2)
        assert scan.problem and scan.mode is None and scan.points == ()
        assert str(path) in caplog.text


class TestReadUserScans:
    def test_newest_first_and_nothing_is_written(self, store):
        old = _write(store, "L1__2026-04-02T11_59_43__a.json")
        new = _write(store, "L2__2026-08-01T15_49_30__b.json")
        before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in (old, new)}
        scans = read_user_scans(_record())
        assert [s.file.lamp_id for s in scans] == ["L2", "L1"]
        assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in (old, new)} == before
        assert sorted(store.iterdir()) == sorted([old, new])

    def test_those_of_a_double_tube_say_their_section(self, stores):
        for section in (1, 2):
            path = _write(stores / "measurements" / "ECC83", f"L7__2026-04-0{section}T10_00_00__a.json",
                          mode=TOPOLOGY_TRIODE)
            data = json.loads(path.read_text(encoding="utf-8"))
            data["scan"]["an"] = section
            path.write_text(json.dumps(data), encoding="utf-8")
        row = {r.key: r for r in build_records(world_lamps(), world_catalogue(), dict(COUNTS))}["ECC83"]
        assert [scan.section for scan in read_user_scans(row)] == [2, 1]

    def test_a_tube_the_tester_does_not_measure_has_none(self, store):
        rows = {r.key: r for r in build_records(world_lamps(), world_catalogue(), {})}
        assert read_user_scans(rows["SMALLDHT"]) == []
        assert not store.exists()


class TestWhatTheLevelsAreCalled:
    """By their setting, as on every other plot: a tester holds the grid a few
    hundredths of a volt below it, and "-7.06" stood at the end of the -7 V."""

    @staticmethod
    def _read(store: Path, lamp_id: str, run: Optional[Dict], off: float) -> "UserScan":
        path = _write(store, f"{lamp_id}__a.json", points=[
            dict(p, ug1=p["ug1"] + off, ih=0.76) for p in _points(levels=(-5.0, -6.0, -7.0))])
        if run is not None:
            data = json.loads(path.read_text(encoding="utf-8"))
            data["scan"]["ug1"] = run
            path.write_text(json.dumps(data), encoding="utf-8")
        return read_scan(_file(path), CARD_UG2)

    @pytest.mark.parametrize("run", [{"start": -7.0, "stop": -5.0, "step": 1.0}, None])
    def test_by_the_run_of_the_scan_or_by_its_readings(self, store, run) -> None:
        scan = self._read(store, "L1", run, -0.06)
        levels = overlay_levels([scan])
        assert levels == pytest.approx([-5.06, -6.06, -7.06])
        assert [overlay_level_names([scan], levels)[level] for level in levels] == pytest.approx([-5.0, -6.0, -7.0])

    def test_of_two_scans_by_the_first_that_has_it(self, store) -> None:
        first = self._read(store, "L1", {"start": -7.0, "stop": -5.0, "step": 1.0}, -0.04)
        second = self._read(store, "L2", {"start": -7.5, "stop": -5.5, "step": 1.0}, -0.55)
        levels = overlay_levels([first, second])
        assert len(levels) == 6
        assert sorted(overlay_level_names([first, second], levels).values()) == pytest.approx(
            [-7.5, -7.0, -6.5, -6.0, -5.5, -5.0])


@pytest.mark.parametrize("sections, said", [(1, None), (2, 2)])
def test_a_scan_of_a_double_tube_names_its_section(store, sections: int, said: Optional[int]) -> None:
    """Two scans "L7 - scan" stood in the list, and nothing told them apart."""
    path = _write(store, "L7__a.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["scan"]["an"] = 2 if sections == 2 else 1
    path.write_text(json.dumps(data), encoding="utf-8")
    assert read_scan(_file(path), CARD_UG2, sections).section == said


def _scan(store: Path, name: str, **kwargs) -> "object":
    return read_scan(_file(_write(store, name, **kwargs)), CARD_UG2)


class TestJoinRefusal:
    def test_with_none_ticked_any_readable_scan_may_be_drawn(self, store):
        assert join_refusal(_scan(store, "L1__a.json"), []) is None
        assert join_refusal(_scan(store, "L2__b.json", raw="x"), []) == JOIN_UNREADABLE

    def test_the_first_ticked_sets_the_mode(self, store):
        pentode = _scan(store, "L1__a.json")
        tied = _scan(store, "L2__b.json", mode=TOPOLOGY_TRIODE_CONNECTED,
                     points=_points(offset=0.0))
        assert join_refusal(tied, [pentode]) == JOIN_OTHER_MODE
        assert join_refusal(pentode, [tied]) == JOIN_OTHER_MODE

    # screen levels are named in whole volts (the supply's setting step):
    # at 200 V the share is a whole number of volts
    FIRST_SCREEN = 200.0

    @pytest.mark.parametrize("share, refusal", [
        (SAME_SCREEN_REL, None), (-SAME_SCREEN_REL, None),
        (1.2 * SAME_SCREEN_REL, JOIN_OTHER_SCREEN), (-1.2 * SAME_SCREEN_REL, JOIN_OTHER_SCREEN)])
    def test_the_first_ticked_sets_the_screen(self, store, share, refusal):
        first = read_scan(_file(_write(store, "L1__a.json",
                                       points=_points(screens=(self.FIRST_SCREEN,)))),
                          self.FIRST_SCREEN)
        screen = self.FIRST_SCREEN * (1 + share)
        other = read_scan(_file(_write(store, "L2__b.json", points=_points(screens=(screen,)))),
                          screen)
        assert first.screen == pytest.approx(self.FIRST_SCREEN)
        assert join_refusal(other, [first]) == refusal

    def test_the_share_is_of_the_first_ticked_screen(self, store):
        # 6 V is 3 % of 200 V and more than 3 % of 194 V
        high = read_scan(_file(_write(store, "L1__a.json", points=_points(screens=(200.0,)))),
                         200.0)
        low = read_scan(_file(_write(store, "L2__b.json", points=_points(screens=(194.0,)))),
                        194.0)
        assert join_refusal(low, [high]) is None
        assert join_refusal(high, [low]) == JOIN_OTHER_SCREEN

    @pytest.mark.parametrize("offset, refusal", [
        (0.0, None), (SCREEN_ON_ANODE_TOLERANCE_V, None), (-SCREEN_ON_ANODE_TOLERANCE_V, None),
        (1.2 * SCREEN_ON_ANODE_TOLERANCE_V, JOIN_OTHER_OFFSET), (-50.0, JOIN_OTHER_OFFSET)])
    def test_a_screen_at_another_distance_from_the_anode_is_another_regime(self, store, offset,
                                                                           refusal):
        first, other = (_scan(store, name, mode=TOPOLOGY_TRIODE_CONNECTED,
                              points=_points(offset=away))
                        for name, away in (("L1__a.json", 0.0), ("L2__b.json", offset)))
        assert join_refusal(other, [first]) == refusal
        assert join_refusal(first, [other]) == refusal

    def test_at_most_four_are_drawn_and_a_ticked_one_stays(self, store):
        ticked = [_scan(store, f"L{i}__a.json") for i in range(OVERLAY_MAX)]
        fifth = _scan(store, "L9__a.json")
        assert join_refusal(fifth, ticked) == JOIN_FULL
        assert join_refusal(ticked[-1], ticked) is None
        assert join_refusal(fifth, ticked[:-1]) is None


class TestOverlayModel:
    def test_the_model_of_the_first_type_the_row_has(self, store):
        record = _record()
        model, model_type = overlay_model(record, _scan(store, "L1__a.json"))
        assert model_type == MODEL_TYPE_KOREN
        assert model.ia(250.0, -7.3, 250.0) == pytest.approx(MODEL.ia(250.0, -7.3, 250.0))

    def test_another_type_when_the_row_has_no_koren(self, store):
        record = dataclasses.replace(_record(), models=(MODEL_TYPE_REEFMAN,))
        model, model_type = overlay_model(record, _scan(store, "L1__a.json"))
        assert model_type == MODEL_TYPE_REEFMAN
        assert model.ia(250.0, -7.3, 250.0) == pytest.approx(
            load_reefman_model("EL84").ia(250.0, -7.3, 250.0))

    def test_the_screen_on_the_anode_reads_the_model_on_that_line(self, store):
        tied = _scan(store, "L1__a.json", mode=TOPOLOGY_TRIODE_CONNECTED,
                     points=_points(offset=5.0))
        model, _ = overlay_model(_record(), tied)
        assert isinstance(model, ScreenOnAnodeModel)
        assert model.ia(200.0, -8.0, 0.0) == pytest.approx(MODEL.ia(200.0, -8.0, 205.0))

    def test_a_row_without_a_model(self, store):
        record = dataclasses.replace(_record(), model=None, models=())
        assert overlay_model(record, _scan(store, "L1__a.json")) == (None, None)


class TestPointOnCurves:
    @staticmethod
    def _nominal(ua: float = CARD_UA, ug2: float = CARD_UG2) -> LampNominal:
        return LampNominal(ua=ua, ug1=CARD_UG1, ug2=ug2, ia=48.0, ig2=5.5, s=11.0, r=40.0,
                           k=19.0)

    @pytest.mark.parametrize("mode, screen, card_ug2, on", [
        (TOPOLOGY_PENTODE, 250.0, 250.0, True),
        (TOPOLOGY_PENTODE, 240.0, 247.2, True),       # 3 % of the scan's 240 V: still on
        (TOPOLOGY_PENTODE, 240.0, 247.3, False),      # just past it
        (TOPOLOGY_PENTODE, 240.0, 232.7, False),      # and below
        (TOPOLOGY_PENTODE, None, 250.0, False),       # a pentode scan without its screen
        (TOPOLOGY_TRIODE_CONNECTED, None, 0.0, True)])  # no screen to differ
    def test_the_cards_point_belongs_to_curves_of_its_own_screen(self, mode, screen,
                                                                  card_ug2, on):
        assert point_on_curves(self._nominal(ug2=card_ug2), mode, screen) is on

    def test_no_point_belongs_to_any_curves(self):
        assert point_on_curves(None, TOPOLOGY_TRIODE_CONNECTED, None) is False
        assert point_on_curves(self._nominal(ua=0.0), TOPOLOGY_TRIODE_CONNECTED, None) is False


class TestScanCurves:
    def test_a_level_cut_short_is_not_a_curve(self, store):
        # one level stopped after a single point, another after two
        cut = [{"ua": 50.0, "ug1": -11.3, "ug2": CARD_UG2, "ia": 1.0},
               {"ua": 50.0, "ug1": -13.3, "ug2": CARD_UG2, "ia": 0.6},
               {"ua": 75.0, "ug1": -13.3, "ug2": CARD_UG2, "ia": 0.7}]
        curves = scan_curves(_scan(store, "L1__a.json", points=_points() + cut))
        assert CURVE_MIN_POINTS == 3
        assert sorted(curves) == sorted(LEVELS)
        assert all(len(c) == len(PLATES) for c in curves.values())


class TestReadings:
    def test_the_card_row_in_the_pentode_mode(self):
        record = _record()
        reading, nominal = card_reading(record, TOPOLOGY_PENTODE, MODEL)
        assert (reading.s, reading.ri, reading.mu, reading.ia) == (11.0, 40.0, 19.0, 48.0)
        assert reading.ia_model == pytest.approx(MODEL.ia(CARD_UA, CARD_UG1, CARD_UG2))
        assert nominal.ua == CARD_UA

    def test_the_card_row_with_the_screen_on_the_anode(self):
        model = ScreenOnAnodeModel(MODEL, 0.0)
        reading, nominal = card_reading(_record(), TOPOLOGY_TRIODE_CONNECTED, model)
        assert nominal is TIED or nominal == TIED
        assert (reading.s, reading.ri, reading.mu, reading.ia) == (11.0, 2.0, 20.0, 34.0)
        # the card's 34 mA are those of the anode and of the screen tied to it
        assert reading.ia_model == pytest.approx(
            MODEL.ia(250.0, -9.2, 250.0) + MODEL.ig2(250.0, -9.2, 250.0))

    def test_no_card_row_for_a_screen_that_kept_away_from_the_anode(self):
        model = ScreenOnAnodeModel(MODEL, -50.0)
        assert card_reading(_record(), TOPOLOGY_TRIODE_CONNECTED, model, -50.0) == (None, None)

    def test_no_card_row_where_the_card_has_no_such_mode(self):
        assert card_reading(_record(tied=None), TOPOLOGY_TRIODE_CONNECTED, MODEL) == (None, None)

    def test_a_scan_reading_low_by_a_fifth(self, store):
        scan = _scan(store, "L1__a.json", points=_points(scale=0.8),
                     srk={"s": 12.1, "r": 36.0, "k": 435.6})
        _, nominal = card_reading(_record(), TOPOLOGY_PENTODE, MODEL)
        reading = scan_reading(scan, nominal, MODEL)
        expected = MODEL.ia(CARD_UA, CARD_UG1, CARD_UG2)
        assert reading.ia == pytest.approx(0.8 * expected)
        assert reading.ia_model == pytest.approx(expected)
        assert reading.ia_change == pytest.approx(-0.2)
        assert reading.s_change == pytest.approx(0.1) and reading.ri_change == pytest.approx(-0.1)
        # a pentode scan's mu is S times Ri: not compared with the card's
        assert reading.mu == pytest.approx(435.6)
        assert not reading.mu_compared and reading.mu_change is None

    def test_the_model_is_read_at_the_screen_of_the_scan(self, store):
        # a scan at 245 V on the screen joins a card rated at 250 V; its Ia and
        # the model's are both read at 245 V
        scan = read_scan(_file(_write(store, "L1__a.json", points=_points(screens=(245.0,)))),
                         CARD_UG2)
        _, nominal = card_reading(_record(), TOPOLOGY_PENTODE, MODEL)
        reading = scan_reading(scan, nominal, MODEL)
        assert scan.screen == pytest.approx(245.0)
        assert reading.ia_model == pytest.approx(MODEL.ia(CARD_UA, CARD_UG1, 245.0))
        assert reading.ia == pytest.approx(MODEL.ia(CARD_UA, CARD_UG1, 245.0))
        assert reading.ia_model != pytest.approx(MODEL.ia(CARD_UA, CARD_UG1, CARD_UG2))

    def test_mu_is_compared_with_the_screen_on_the_anode(self, store):
        scan = _scan(store, "L1__a.json", mode=TOPOLOGY_TRIODE_CONNECTED,
                     points=_points(offset=0.0, levels=(-7.2, -9.2, -11.2)),
                     srk={"s": 11.0, "r": 2.0, "k": 22.0})
        model = ScreenOnAnodeModel(MODEL, 0.0)
        _, nominal = card_reading(_record(), TOPOLOGY_TRIODE_CONNECTED, model)
        reading = scan_reading(scan, nominal, model)
        assert reading.mu_compared and reading.mu_change == pytest.approx(0.1)
        # a tube that is its model reads as the model: with its screen's current
        assert reading.ia == pytest.approx(
            MODEL.ia(250.0, -9.2, 250.0) + MODEL.ig2(250.0, -9.2, 250.0))
        assert reading.ia_change == pytest.approx(0.0, abs=1e-9)
        # S and Ri of a scan are of the anode alone, the card's of the two together
        assert (reading.s, reading.ri) == (11.0, 2.0)
        assert reading.s_change is None and reading.ri_change is None

    def test_a_point_outside_the_scan_is_not_read(self, store):
        scan = _scan(store, "L1__a.json", points=_points(levels=(-1.0, -2.0, -3.0)))
        _, nominal = card_reading(_record(), TOPOLOGY_PENTODE, MODEL)
        reading = scan_reading(scan, nominal, MODEL)
        assert reading.ia is None and reading.ia_change is None
        assert reading.ia_model == pytest.approx(MODEL.ia(CARD_UA, CARD_UG1, CARD_UG2))

    @pytest.mark.parametrize("change, expected", [
        (MEASURED_DIFFERENCE_REL, True), (-MEASURED_DIFFERENCE_REL, True),
        (0.98 * MEASURED_DIFFERENCE_REL, False), (-0.98 * MEASURED_DIFFERENCE_REL, False),
        (None, False)])
    def test_the_mark_of_a_measured_value(self, change, expected):
        assert marked(change) is expected
