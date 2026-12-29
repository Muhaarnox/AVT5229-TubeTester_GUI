"""A sweep is read at a point as its curves are drawn: the row standing
there, else straight between the two rows around it, and nothing outside
its rows — the nearest row there is the figure of another point
(``read_sweep_at``). A third harmonic one of the two rows did not read is
not read between them, and the THD between them is marked as the second
harmonic alone. Its readers: the crosshair of the sweep plots and the
engine column of the LTspice check by drive (which took the nearest row
at any distance: at a drive of 0.5 V it printed the row of ±2 V).
"""
from __future__ import annotations

import math
import random
from typing import Dict, List

import pytest

from app.amp_report_pdf import EngineFigures, build_verify_table_html
from i18n_setup import t
from lm19.amplifier import read_sweep_at
from lm19.amplifier.constants import KEY_HD3_NOT_READ
from lm19.label_formats import NO_VALUE
from lm19.ltspice_verify import VerifyResult, VerifyRun

AXIS = "half_swing"
# three rows: the first read no third harmonic
ROWS: List[Dict] = [
    {AXIS: 1.0, "thd": 2.0, "hd2": 2.0, "hd3": None, "pout_mw": 10.0,
     KEY_HD3_NOT_READ: True},
    {AXIS: 2.0, "thd": 3.0, "hd2": 2.5, "hd3": 1.0, "pout_mw": 40.0,
     KEY_HD3_NOT_READ: False},
    {AXIS: 3.0, "thd": 5.0, "hd2": 4.0, "hd3": 3.0, "pout_mw": 90.0,
     KEY_HD3_NOT_READ: False},
]
SEED = 1216


class TestTheReader:

    def test_a_row_standing_there_is_that_row(self) -> None:
        for row in ROWS:
            read = read_sweep_at(ROWS, AXIS, row[AXIS])
            assert read == row
            assert read is not row

    def test_between_two_rows_it_is_read_straight(self) -> None:
        read = read_sweep_at(ROWS, AXIS, 2.5)
        assert read[AXIS] == pytest.approx(2.5)
        assert read["thd"] == pytest.approx(4.0)
        assert read["hd2"] == pytest.approx(3.25)
        assert read["hd3"] == pytest.approx(2.0)
        assert read["pout_mw"] == pytest.approx(65.0)
        assert read[KEY_HD3_NOT_READ] is False

    def test_a_figure_one_row_lacks_is_not_read_between(self) -> None:
        read = read_sweep_at(ROWS, AXIS, 1.25)
        assert "hd3" not in read
        assert read["thd"] == pytest.approx(2.25)
        assert read[KEY_HD3_NOT_READ] is True

    def test_nor_when_the_row_after_lacks_it(self) -> None:
        """The twin: the row that read no third harmonic stands after
        the one that did."""
        rows = [ROWS[1], dict(ROWS[0], **{AXIS: 2.5})]
        read = read_sweep_at(rows, AXIS, 2.25)
        assert "hd3" not in read
        assert read["thd"] == pytest.approx(2.5)
        assert read[KEY_HD3_NOT_READ] is True

    @pytest.mark.parametrize("at", [0.5, 0.999, 3.001, 4.0])
    def test_nothing_outside_the_rows(self, at: float) -> None:
        assert read_sweep_at(ROWS, AXIS, at) is None

    @pytest.mark.parametrize("row, toward", [(0, -math.inf), (2, math.inf)])
    def test_an_ulp_off_the_end_is_the_end(self, row: int,
                                            toward: float) -> None:
        """The last swing of a sweep, start + span × 1.0, is the swing of
        the panel but for an ulp: the drive of the panel reads that row,
        not a dash."""
        end = ROWS[row][AXIS]
        assert read_sweep_at(ROWS, AXIS, math.nextafter(end, toward)) == (
            ROWS[row])

    @pytest.mark.parametrize("share, standing", [(0.5e-9, True),
                                                 (2e-9, False)])
    def test_how_near_is_at_the_row(self, share: float,
                                    standing: bool) -> None:
        """Both ends of how near a point stands at a row: a share of the
        point, not a step of the sweep."""
        end = ROWS[2][AXIS]
        read = read_sweep_at(ROWS, AXIS, end * (1.0 + share))
        assert (read == ROWS[2]) is standing
        assert (read is None) is not standing

    def test_no_rows_read_nothing(self) -> None:
        assert read_sweep_at([], AXIS, 1.0) is None
        assert read_sweep_at([ROWS[0]], AXIS, 1.5) is None
        assert read_sweep_at([ROWS[0]], AXIS, 1.0) == ROWS[0]

    def test_the_order_of_the_rows_is_their_axis(self) -> None:
        shuffled = list(ROWS)
        random.Random(SEED).shuffle(shuffled)
        assert shuffled != ROWS
        assert read_sweep_at(shuffled, AXIS, 2.5) == read_sweep_at(
            ROWS, AXIS, 2.5)

    def test_rows_without_the_axis_are_no_rows(self) -> None:
        rows = ROWS + [{"thd": 99.0}]
        assert read_sweep_at(rows, AXIS, 2.5) == read_sweep_at(
            ROWS, AXIS, 2.5)


def _run(swing: float, thd: float) -> VerifyRun:
    return VerifyRun(half_swing=swing, thd_pct=thd, hd_pct={2: 1.0, 3: 1.0},
                     pout_fund_mw=100.0, ia_avg_ma=20.0)


class TestTheCheckByDrive:
    """The engine column of the LTspice check by drive: the engine's
    sweep at the drive of each run, a dash where the sweep has no rows
    around it."""

    def _cells(self) -> Dict[str, str]:
        runs = [_run(0.5, 0.7), _run(1.5, 2.6), _run(2.5, 4.2),
                _run(3.0, 5.1)]
        ref = EngineFigures("engine", thd=5.0, hd2=4.0, hd3=3.0, pout_fund_mw=90.0,
                            pout_is_fund=True, sweep_amp=ROWS)
        html = build_verify_table_html(
            VerifyResult(runs=runs, basis="LTspice"), ref)
        table = html.split(t("report.Verify_sweep_title"), 1)[1]
        cells: Dict[str, str] = {}
        for run in runs:
            row = table.split(f"<tr><td>{run.half_swing:.2f}</td><td>", 1)[1]
            cells[f"{run.half_swing:.2f}"] = row.split("</td>", 1)[0]
        return cells

    def test_below_the_rows_a_dash(self) -> None:
        assert self._cells()["0.50"] == NO_VALUE

    def test_between_rows_as_the_curve_is_drawn(self) -> None:
        cells = self._cells()
        assert cells["2.50"] == "4.00"
        assert cells["3.00"] == "5.00"

    def test_beside_a_row_without_its_third_the_mark(self) -> None:
        assert self._cells()["1.50"] == "2.50" + t("amp.thd_hd2_only")

    def test_the_full_drive_an_ulp_past_the_last_row(self) -> None:
        """The drive of the panel, an ulp above the last swing of the
        sweep: the engine's figure there, not a dash."""
        full = math.nextafter(ROWS[-1][AXIS], math.inf)
        ref = EngineFigures("engine", thd=5.0, hd2=4.0, hd3=3.0, pout_fund_mw=90.0,
                            pout_is_fund=True, sweep_amp=ROWS)
        html = build_verify_table_html(
            VerifyResult(runs=[_run(1.5, 2.6), _run(full, 5.1)],
                         basis="LTspice"), ref)
        table = html.split(t("report.Verify_sweep_title"), 1)[1]
        assert f"<tr><td>{full:.2f}</td><td>5.00</td>" in table
