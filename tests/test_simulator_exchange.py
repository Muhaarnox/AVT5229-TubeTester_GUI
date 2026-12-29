"""Measured data leaving the application and coming back.

Export and import are pinned on synthetic tables elsewhere. What a
measured run adds is that the numbers crossing the boundary are the
numbers an instrument produced -- whole-volt setpoints, currents with
a decimal the firmware actually sends, a grid cut where the tube ran
out of power -- and that they survive the trip unchanged.

The PDF is checked on the PDF, not on the lines that went into it:
the text layer is extracted from the written file, so a report that
renders blank cannot pass.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pytest


from tests._sim_rig import (
    DEFAULT_UH,
    open_link,
    run_and_stamp,
    scan_settings,
)
from i18n_setup import translator_for
from lm19.csv_export import format_csv
from lm19.csv_import import (
    detect_columns,
    detect_separator,
    parse_csv,
    skip_comment_lines,
)
from lm19.scan.settings import ScanRange
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import FAST_SETTLE_SCALE, virtual_timebase
from lm19.utracer_export import format_utd, points_of_the_matrix
from lm19.utracer_import import parse_utd, utd_to_lm19_points
from lm19.version import APP_VERSION

pytest.importorskip("PySide6")

TUBE = "6N6P"
LAMP_ID = "L1"
MEASUREMENT_NAME = "exchange"
TIMESTAMP = "2026-11-16T10:00:00"

# A complete rectangular grid: no curve is cut by the power limit, so
# the matrix formats have every cell they need.
UA = ScanRange(start=60.0, stop=150.0, step=30.0)
UG1 = ScanRange(start=-14.0, stop=-8.0, step=2.0)
TUBE_PA_MAX_W = 4.8
_SETTLE_S = 0.1

CSV_SEPARATOR = ";"
# The protocol carries whole volts and tenths of a milliamp; a value
# that makes the trip intact comes back inside printing precision.
_V_TOL = 0.051
_MA_TOL = 0.011


@pytest.fixture(scope="module")
def measured() -> List[Dict]:
    own = SimulatorSession()
    own.set_noise(False)
    with virtual_timebase(own, settle_scale=FAST_SETTLE_SCALE):
        link = open_link(own, TUBE, LAMP_ID)
        points = run_and_stamp(link, scan_settings(
            ua=UA, ug1=UG1, is_triode=True,
            settle_s=_SETTLE_S, pa_max_w=TUBE_PA_MAX_W,
        ))
    assert points, "the scan collected nothing"
    return points


def _grid(points: List[Dict]) -> Dict:
    """Measured current keyed by the setpoint it was measured at."""
    return {(round(p["ua"], 1), round(p["ug1"], 1)): p["ia"] for p in points}


class TestCsvRoundTrip:
    @pytest.fixture(scope="class")
    def text(self, measured) -> str:
        return format_csv(measured, tube_type=TUBE, lamp_id=LAMP_ID,
                          name=MEASUREMENT_NAME, timestamp=TIMESTAMP,
                          separator=CSV_SEPARATOR, is_triode=True)

    def test_the_file_says_what_it_holds(self, text):
        assert TUBE in text and LAMP_ID in text

    def test_the_separator_is_the_one_asked_for(self, text):
        assert detect_separator(text) == CSV_SEPARATOR

    def test_every_measured_point_comes_back(self, measured, text):
        """Imported through the same column detection the dialog uses."""
        lines = skip_comment_lines(text.splitlines())
        headers = lines[0].split(CSV_SEPARATOR)
        mapping = detect_columns(headers)
        assert mapping, headers

        stats: Dict = {}
        back = parse_csv(text, mapping, separator=CSV_SEPARATOR, stats=stats)
        assert not stats.get("skipped_rows"), stats
        assert len(back) == len(measured)

        original, restored = _grid(measured), _grid(back)
        assert set(restored) == set(original)
        for key, ia in original.items():
            assert restored[key] == pytest.approx(ia, abs=_MA_TOL), key

    def test_a_dropped_row_would_be_counted(self, measured, text):
        """The importer reports its losses rather than filling in zeros:
        every row it cannot read is counted, every other one is taken."""
        lines = skip_comment_lines(text.splitlines())
        mapping = detect_columns(lines[0].split(CSV_SEPARATOR))
        width = len(lines[0].split(CSV_SEPARATOR))
        # a row of no numbers, and a row without its anode current
        unreadable = ["nonsense" + CSV_SEPARATOR + "rows",
                      CSV_SEPARATOR.join("x" if mapping.get(i) == "ia" else "1.0"
                                         for i in range(width))]
        stats: Dict = {}
        points = parse_csv(text + "\n" + "\n".join(unreadable) + "\n",
                           mapping, separator=CSV_SEPARATOR, stats=stats)
        assert stats.get("skipped_rows") == len(unreadable), stats
        assert len(points) == len(measured)


class TestUtdRoundTrip:
    @pytest.fixture(scope="class")
    def utd_path(self, measured, tmp_path_factory) -> Path:
        path = tmp_path_factory.mktemp("utd") / "measured.utd"
        path.write_text(format_utd(measured), encoding="utf-8")
        return path

    def test_the_file_parses(self, utd_path):
        parsed = parse_utd(str(utd_path))
        assert parsed["x_values"] and parsed["step_values"]

    def test_the_grid_survives(self, measured, utd_path):
        """What the matrix holds comes back: the points at the anode
        voltages the curves have in common."""
        parsed = parse_utd(str(utd_path))
        back = utd_to_lm19_points(parsed, vs=0.0, vh=DEFAULT_UH)
        _levels, written, _left_out = points_of_the_matrix(measured)
        original, restored = _grid(written), _grid(back)
        assert len(original) > len(_grid(measured)) // 2
        assert set(restored) == set(original), (
            sorted(set(original) ^ set(restored)))
        for key, ia in original.items():
            assert restored[key] == pytest.approx(ia, abs=_MA_TOL), key

    def test_a_point_left_out_stands_where_no_other_curve_was_measured(
        self, measured,
    ) -> None:
        """A scan ends a curve short of the power limit at a voltage of
        its own; such a point has no row in the matrix, and the count
        says how many there are."""
        _levels, written, left_out = points_of_the_matrix(measured)
        missing = [p for p in measured if p not in written]
        assert len(missing) == left_out
        for point in missing:
            beside = [p for p in measured
                      if abs(p["ua"] - point["ua"]) < _V_TOL
                      and abs(p["ug1"] - point["ug1"]) > _V_TOL]
            assert beside == [], point

    def test_the_voltages_survive(self, measured, utd_path):
        parsed = parse_utd(str(utd_path))
        back = utd_to_lm19_points(parsed, vs=0.0, vh=DEFAULT_UH)
        for point in back:
            assert min(abs(point["ua"] - p["ua"]) for p in measured) < _V_TOL


class TestThePdfReport:
    @pytest.fixture(scope="class")
    def pdf_pages(self, qapp, measured, tmp_path_factory) -> List[str]:
        from app.report import generate_pdf_report

        path = tmp_path_factory.mktemp("report") / "scan.pdf"
        from PySide6.QtGui import QPixmap

        # a square plot is as tall as the page is wide: the second cannot
        # stand under the first, and the report has more than one page
        picture = QPixmap(1000, 1000)
        picture.fill()
        generate_pdf_report(
            str(path), tube_type=TUBE, lamp_id=LAMP_ID, points=measured,
            scan_meta={"timestamp": TIMESTAMP, "name": MEASUREMENT_NAME,
                       "tube_type": TUBE, "lamp_id": LAMP_ID},
            plot_image=picture, transfer_image=picture,
        )
        assert path.read_bytes().startswith(b"%PDF")
        return _page_texts(path)

    @pytest.fixture(scope="class")
    def pdf_text(self, pdf_pages) -> str:
        return "\n".join(pdf_pages)

    def test_it_names_the_tube_and_the_specimen(self, pdf_text):
        assert TUBE in pdf_text
        assert LAMP_ID in pdf_text

    def test_it_counts_the_points_it_reports(self, measured, pdf_text):
        assert translator_for("en")("report.Scan_points",
                                    n=len(measured)) in pdf_text

    def test_every_page_carries_the_build(self, pdf_pages):
        """A report whose build cannot be identified is not reproducible:
        each page says it, a page printed alone too."""
        assert len(pdf_pages) >= 2
        for number, page in enumerate(pdf_pages, start=1):
            assert APP_VERSION in page, number

    def test_a_report_of_another_tube_differs(self, qapp, measured,
                                              tmp_path_factory):
        """Discriminates a reader that returns the same text whatever."""
        from app.report import generate_pdf_report

        other = tmp_path_factory.mktemp("report2") / "other.pdf"
        generate_pdf_report(
            str(other), tube_type="EL84", lamp_id="Z9", points=measured,
            scan_meta={"timestamp": TIMESTAMP, "name": MEASUREMENT_NAME},
        )
        text = _extracted_text(other)
        assert "EL84" in text
        assert LAMP_ID not in text


def _page_texts(path: Path) -> List[str]:
    """The text layer of each page of a written PDF, as a reader sees it."""
    from PySide6.QtPdf import QPdfDocument

    doc = QPdfDocument()
    assert doc.load(str(path)) == QPdfDocument.Error.None_, path
    assert doc.pageCount() >= 1
    return [doc.getAllText(page).text() for page in range(doc.pageCount())]


def _extracted_text(path: Path) -> str:
    """The text layer of a written PDF, as a reader would see it."""
    return "\n".join(_page_texts(path))
