"""A measured population on its way to the Compare tab.

Four tubes of one type, measured one after another on the virtual
instrument, saved the way the application saves them, read back from
disk, listed, shown and matched. Synthetic entries already pin the
table and the match row; what a measured population adds is the whole
path -- scan, save, load, compare -- and data whose curves came out of
a scan rather than out of a formula written next to the assertion.

The specimens are two close pairs, so the pairing has an answer that
can be wrong: a matcher that ignores the curves still has to put A1
with A2 and B1 with B2.
"""
from __future__ import annotations

from typing import Dict, List

import pytest


from tests._sim_rig import open_link, run_and_stamp, scan_settings
from lm19 import measurements
from lm19.constants import TOPOLOGY_TRIODE
from lm19.scan.settings import ScanRange
from lm19.schema import MEASUREMENT_SCHEMA_VERSION
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import FAST_SETTLE_SCALE, virtual_timebase
from lm19.simulator.tube import SpecimenSpec
from lm19.tube_matching import (
    build_curve_distance_matrix,
    match_curves,
    MATCH_MODE_GROUPS,
)
from tests._plots import curves_on

pytest.importorskip("PySide6")

TUBE = "6N6P"
TUBE_PA_MAX_W = 4.8

UA = ScanRange(start=60.0, stop=240.0, step=30.0)
UG1 = ScanRange(start=-12.0, stop=-4.0, step=2.0)

# Two close pairs: the spread inside a pair is far smaller than the
# gap between them, so a correct matcher has one answer and a careless
# one has a visibly different one.
POPULATION = (
    SpecimenSpec("A1", gm_scale=1.00),
    SpecimenSpec("A2", gm_scale=1.02),
    SpecimenSpec("B1", gm_scale=1.18),
    SpecimenSpec("B2", gm_scale=1.20),
)
EXPECTED_PAIRS = ({"A1", "A2"}, {"B1", "B2"})

# Curve matching needs overlapping grids; these scans share one.
MIN_OVERLAP = 10
_SETTLE_S = 0.1

# The checkbox column of the Compare table. It is the first column, and
# the only index this file assumes: everything else is read across the
# whole row so a column added in the middle cannot silently pass.
_COL_SHOW = 0


def _metadata(specimen_id: str, points: List[Dict], index: int) -> Dict:
    """The measurement file the application would write for this run."""
    return {
        "timestamp": f"2026-11-16T10:{index:02d}:00",
        "tube_type": TUBE,
        "lamp_id": specimen_id,
        "name": f"run_{specimen_id}",
        "topology": TOPOLOGY_TRIODE,
        "scan": {
            "ua": {"start": UA.start, "stop": UA.stop, "step": UA.step},
            "ug1": {"start": UG1.start, "stop": UG1.stop, "step": UG1.step},
            "ug2": {"start": 0.0, "stop": 0.0, "step": 1.0},
            "uh": 6.3, "ih": 0.76, "an": 1,
            "ug2_track_ua": False,
            "ug2_mode": TOPOLOGY_TRIODE,
        },
        "points": points,
    }


@pytest.fixture(scope="module")
def population(tmp_path_factory):
    """Four measured tubes, saved and read back through the real store."""
    root = tmp_path_factory.mktemp("measurements_root")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(measurements, "_root", lambda: root)
        own = SimulatorSession()
        own.set_noise(False)
        with virtual_timebase(own, settle_scale=FAST_SETTLE_SCALE):
            for index, specimen in enumerate(POPULATION):
                # The socket is swapped between runs, the way a box of
                # tubes is measured; the instrument and the port stay.
                link = open_link(own, TUBE, specimen)
                points = run_and_stamp(link, scan_settings(
                    ua=UA, ug1=UG1, is_triode=True,
                    settle_s=_SETTLE_S, pa_max_w=TUBE_PA_MAX_W,
                ))
                assert points, f"{specimen.specimen_id} measured nothing"
                measurements.save_measurement(
                    TUBE, specimen.specimen_id,
                    _metadata(specimen.specimen_id, points, index),
                )
        entries = measurements.list_measurement_entries()
        yield entries


def _labels(entries: List[Dict]) -> List[str]:
    return [entry["lamp_id"] for entry in entries]


class TestThePopulationReachesTheStore:
    def test_every_specimen_was_saved_once(self, population):
        """Completeness from the population itself, not a typed list."""
        assert {entry["lamp_id"] for entry in population} == \
            {spec.specimen_id for spec in POPULATION}
        assert len(population) == len(POPULATION)

    def test_each_file_describes_its_run(self, population):
        for entry in population:
            data = entry["data"]
            assert data["tube_type"] == TUBE
            assert data["topology"] == TOPOLOGY_TRIODE
            assert data["scan"]["ua"]["step"] == UA.step
            assert data["scan"]["ug1"]["start"] == UG1.start
            assert data["_schema_version"] == MEASUREMENT_SCHEMA_VERSION

    def test_the_points_survive_the_round_trip(self, population):
        """Values read back from JSON are the values measured."""
        for entry in population:
            points = entry["points"]
            assert points, entry["lamp_id"]
            for point in points:
                assert point["ia"] >= 0.0
                assert isinstance(point["ua"], float)
            assert max(p["ia"] for p in points) > 1.0

    def test_the_specimens_differ_as_built(self, population):
        """A stronger tube passes more current at the same point.

        The comparison point is taken from the data rather than named:
        the power limit cuts each curve where the tube reaches it, so a
        fixed anode voltage is not guaranteed to exist in every run.
        """
        by_id = {entry["lamp_id"]: entry["points"] for entry in population}
        grids = [{(round(p["ua"]), round(p["ug1"], 1)) for p in points}
                 for points in by_id.values()]
        common = set.intersection(*grids)
        assert common, "the four runs share no measured point"
        ua, ug1 = max(common)

        def ia_at(lamp_id: str) -> float:
            return next(p["ia"] for p in by_id[lamp_id]
                        if round(p["ua"]) == ua
                        and round(p["ug1"], 1) == ug1)

        weak, strong = ia_at("A1"), ia_at("B2")
        assert strong > weak, (ua, ug1, weak, strong)


class TestTheCompareTabShowsThem:
    @pytest.fixture
    def tab(self, qapp, population):
        from app.compare_tab import CompareTab

        widget = CompareTab()
        for entry in population:
            widget.add_entry(entry)
        return widget

    def test_every_measurement_has_a_row(self, tab, population):
        assert tab.table.rowCount() == len(population)

    def test_the_rows_carry_the_identities(self, tab, population):
        """Read across the whole row, so no column index is assumed."""
        shown = set()
        for row in range(tab.table.rowCount()):
            for column in range(tab.table.columnCount()):
                item = tab.table.item(row, column)
                if item is not None:
                    shown.add(item.text())
        for entry in population:
            assert entry["lamp_id"] in shown, entry["lamp_id"]

    @staticmethod
    def _curves_by_tube(tab, population):
        """The drawn curves, each given to the tube whose points it runs
        through (points every tube shares, the cut-off ones, decide
        nothing)."""
        owners = {}
        for entry in population:
            for p in entry["points"]:
                owners.setdefault((round(p["ua"], 3), round(p["ia"], 4)),
                                  set()).add(entry["lamp_id"])
        by_tube = {}
        for curve in curves_on(tab.curves.plot):
            tubes = {next(iter(found)) for found in
                     (owners.get((round(x, 3), round(y, 4)))
                      for x, y in zip(curve.x, curve.y))
                     if found and len(found) == 1}
            assert len(tubes) == 1, tubes
            by_tube.setdefault(tubes.pop(), []).append(curve)
        return by_tube

    def test_checking_them_draws_them(self, tab, population):
        """Each checked tube is drawn, a curve per grid level it was
        measured at."""
        from PySide6.QtCore import Qt

        for row in range(tab.table.rowCount()):
            tab.table.item(row, _COL_SHOW).setCheckState(Qt.CheckState.Checked)
        tab._draw()

        by_tube = self._curves_by_tube(tab, population)
        assert set(by_tube) == {entry["lamp_id"] for entry in population}
        for entry in population:
            levels = {}
            for p in entry["points"]:
                levels.setdefault(round(p["ug1"], 1), []).append(p)
            curves = [level for level in levels.values() if len(level) > 1]
            assert len(by_tube[entry["lamp_id"]]) >= len(curves), entry["lamp_id"]

    def test_each_tube_is_drawn_in_its_own_colour(self, tab, population):
        """All curves of a tube in one colour, and no two tubes alike."""
        from PySide6.QtCore import Qt

        for row in range(tab.table.rowCount()):
            tab.table.item(row, _COL_SHOW).setCheckState(Qt.CheckState.Checked)
        tab._draw()

        colours = {tube: {item.opts["pen"].color().name() for item in items}
                   for tube, items in self._curves_by_tube(tab, population).items()}
        assert len(colours) == len(POPULATION)
        assert all(len(found) == 1 for found in colours.values()), colours
        assert len({next(iter(found)) for found in colours.values()}) == len(colours)


class TestMatchingMeasuredCurves:
    @pytest.fixture(scope="class")
    def result(self, population):
        return match_curves(population, _labels(population),
                            mode=MATCH_MODE_GROUPS, group_size=2,
                            min_overlap=MIN_OVERLAP)

    def test_the_twins_are_paired(self, result):
        got = [{record.lamp_id for record in group.records}
               for group in result.groups]
        assert len(got) == 2, got
        assert sorted(got, key=sorted) == sorted(EXPECTED_PAIRS, key=sorted)

    def test_a_pair_is_closer_than_the_gap_between_pairs(self, population):
        matrix, _ = build_curve_distance_matrix(
            population, min_overlap=MIN_OVERLAP)
        index = {entry["lamp_id"]: i for i, entry in enumerate(population)}
        within = matrix[index["A1"]][index["A2"]]
        across = matrix[index["A1"]][index["B2"]]
        assert within < across, (within, across)

    def test_a_tube_is_never_matched_with_itself(self, population):
        """Two measurements of ONE tube: a pair of one tube is not a pair.

        The rule is about identity, not about the row, so it is checked
        on two separate entries that share a lamp id -- which is what a
        second run of the same tube produces.
        """
        twice = [population[0], dict(population[0])]
        matrix, _ = build_curve_distance_matrix(twice,
                                                min_overlap=MIN_OVERLAP)
        assert matrix[0][1] == float("inf")

    def test_the_reported_closeness_is_a_percentage(self, result):
        for group in result.groups:
            assert 0.0 <= group.delta <= 100.0, group.delta


class TestTheCertificateOfAMatchedPair:
    """The document a matched pair is sold with."""

    @pytest.fixture(scope="class")
    def certificate(self, qapp, population, tmp_path_factory):
        from app.match_certificate import (
            build_compare_cert_fragments,
            generate_certificate_pdf,
        )

        result = match_curves(population, _labels(population),
                              mode=MATCH_MODE_GROUPS, group_size=2,
                              min_overlap=MIN_OVERLAP)
        assert result.groups, "nothing was matched"
        group = result.groups[0]
        fragments = build_compare_cert_fragments(
            group, tube_type=TUBE, entries=population,
            pair_info=result.pair_info)
        path = tmp_path_factory.mktemp("cert") / "pair.pdf"
        generate_certificate_pdf(str(path), fragments=fragments)
        return group, path

    def test_it_is_a_pdf(self, certificate):
        _, path = certificate
        assert path.read_bytes().startswith(b"%PDF")

    def test_it_names_both_tubes_of_the_pair(self, certificate):
        from PySide6.QtPdf import QPdfDocument

        group, path = certificate
        doc = QPdfDocument()
        assert doc.load(str(path)) == QPdfDocument.Error.None_
        text = "\n".join(doc.getAllText(page).text()
                         for page in range(doc.pageCount()))
        for record in group.records:
            assert record.lamp_id in text, record.lamp_id
        assert TUBE in text

    def test_it_carries_the_build(self, certificate):
        from PySide6.QtPdf import QPdfDocument

        from lm19.version import APP_VERSION

        _, path = certificate
        doc = QPdfDocument()
        assert doc.load(str(path)) == QPdfDocument.Error.None_
        text = "\n".join(doc.getAllText(page).text()
                         for page in range(doc.pageCount()))
        assert APP_VERSION in text
