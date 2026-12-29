"""PDF reports: sections, language, options dialog, print render.

Pins:
- section model: source-of-truth enumeration REPORT_SECTIONS gates
  build_report_lines (each section has an on/off twin);
- config CSV parsing (unknown tokens dropped loudly);
- language: locales/*.json auto-discovery (a dropped-in file appears
  without code changes), translator isolation from the global t();
- options dialog: grey-out with reason, presets, disabled checkbox can
  never smuggle a section in, session don't-ask flow;
- export_pdf call-site: chosen sections/language reach the generator,
  unavailable sections are clipped even when the config CSV names them;
- render_plot_pixmap: print-resolution export + loud grab() fallback.
"""

import json
import logging
import re
import shutil
from contextlib import contextmanager, nullcontext
from dataclasses import fields
from pathlib import Path

import pytest

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtPdf import QPdfDocument
from PySide6.QtWidgets import QApplication, QDialog, QWidget

import i18n_setup
from i18n_setup import available_locales, t, translator_for
from app.exports.pictures import Member
from app.report import ReportStage, build_report_lines, generate_pdf_report
from app.report_sections import (
    BRIEF_SECTION_IDS,
    REPORT_SECTIONS,
    SECTION_IDS,
    sections_from_config,
)
from app.report_options_dialog import (
    ReportOptions,
    ReportOptionsDialog,
    ask_report_options,
    reset_session,
)
from lm19.amp_engine import AmpParams
from lm19.amplifier.constants import HD_METHOD_CHEBYSHEV
from lm19.app_config import AppConfig
from lm19.label_formats import MINUS_SIGN, curve_end_label
from lm19.plot_look import LABEL_DETAIL_NAMED, LABEL_DETAIL_UNIT
from lm19.quality import QualityReport
from tests._plots import names_in_the_legend
from tests._tube_fixtures import lamp
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE_CONNECTED,
    VERDICT_GOOD,
)


def _localized_report_locales() -> list:
    """Non-default locales that actually localize reports (sentinel:
    report.Title differs from the en rendering). Derived from
    locales/*.json — no language is hardcoded; a locale relying on the
    en fallback for reports is excluded by design (fallback is legal
    and carries nothing to discriminate)."""
    en_title = translator_for("en")("report.Title", tube="X")
    out = [loc for loc in available_locales()
           if loc != "en"
           and translator_for(loc)("report.Title", tube="X") != en_title]
    assert out, "no localized report locale found — pins would vanish"
    return out

# Full data kit: every text section has data → present unless toggled off.
_SCAN_META = {
    "timestamp": "2026-07-10T15:30:00",
    "name": "morning_run",
    "topology": TOPOLOGY_PENTODE,
    "scan": {
        "ua": {"start": 0.0, "stop": 300.0, "step": 10.0},
        "ug1": {"start": -20.0, "stop": 0.0, "step": 2.0},
        "ug2": {"start": 250.0, "stop": 250.0, "step": 0.0},
        "uh": 6.3, "ih": 0.76,
        "ug2_mode": TOPOLOGY_PENTODE,
    },
}
_STAGE = ReportStage(
    params=AmpParams(),
    figures={"thd": 1.6, "hd2": 1.5, "hd3": 0.4, "pout_mw": 1800.0,
             "ua_0": 250.0, "ia_0": 8.0, "ug1_0": -7.0,
             "method": HD_METHOD_CHEBYSHEV})
_QUALITY_POINT = {"ua": 250.0, "ug1": -2.0, "ug2": 250.0, "ia": 7.84}

# Marker substring per text section — the completeness assert below forces
# this map to grow whenever REPORT_SECTIONS gains a new text section.
_SECTION_MARKERS = {
    "nominal": "Catalogue point:",
    "scan_settings": "Scan:",
    "srk": "S, mA/V",
    "quality": "Verdict:",
    "distortion": "Distortion:",
}
_PLOT_SECTIONS = {"plot_curves", "plot_transfer"}


@pytest.fixture(autouse=True)
def _fresh_session():
    reset_session()
    yield
    reset_session()


@pytest.fixture(autouse=True)
def _document_plots_let_go(monkeypatch):
    """Every off-screen plot a test makes for a picture of a document is
    deleted when the test ends. Left to the garbage collector, such a
    plot is taken apart in the middle of a later test, in an order Qt
    does not expect."""
    import shiboken6
    from PySide6.QtCore import QEvent

    from app.exports import pictures
    made = []
    real = pictures._document_plot

    def recorded(*args, **kwargs):
        widget = real(*args, **kwargs)
        made.append(widget)
        return widget

    monkeypatch.setattr(pictures, "_document_plot", recorded)
    yield
    for widget in made:
        # a plot closed already has let its plot item go
        if shiboken6.isValid(widget) and widget.plotItem is not None:
            widget.close()
            widget.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def _full_lines(sections=None, tr=None):
    return build_report_lines(
        "EL84", "L01", lamp_config=lamp("EL84", socket="B"),
        points=[{"ua": 1.0}], srk={"s": 11.0, "r": 38.0, "k": 418.0},
        quality=QualityReport(98.0, 102.0, 95.0, VERDICT_GOOD, score=100.0,
                              point=_QUALITY_POINT),
        stage=_STAGE, mfg_date="1962-05",
        sections=sections, scan_meta=_SCAN_META, tr=tr,
        mode=TOPOLOGY_PENTODE,
    )


def _text(lines) -> str:
    return "\n".join(txt for _, txt in lines)


# ----------------------------------------------------------------------
# Section model
# ----------------------------------------------------------------------


class TestSectionModel:
    def test_marker_map_covers_every_text_section(self):
        """Ratchet: adding a section to REPORT_SECTIONS must extend the
        marker map (and thereby the on/off twins below)."""
        text_sids = SECTION_IDS - _PLOT_SECTIONS
        assert set(_SECTION_MARKERS) == text_sids

    def test_section_ids_unique(self):
        sids = [s.sid for s in REPORT_SECTIONS]
        assert len(sids) == len(set(sids))

    def test_brief_preset_is_subset(self):
        assert BRIEF_SECTION_IDS < SECTION_IDS

    @pytest.mark.parametrize("sid", sorted(_SECTION_MARKERS))
    def test_section_present_when_enabled(self, sid):
        assert _SECTION_MARKERS[sid] in _text(_full_lines(sections=None))

    @pytest.mark.parametrize("sid", sorted(_SECTION_MARKERS))
    def test_section_absent_when_disabled(self, sid):
        secs = set(SECTION_IDS) - {sid}
        assert _SECTION_MARKERS[sid] not in _text(_full_lines(sections=secs))

    def test_sections_from_config_defaults(self):
        assert sections_from_config("") == {
            s.sid for s in REPORT_SECTIONS if s.default_on}

    def test_sections_from_config_csv_subset(self):
        assert sections_from_config(" srk, plot_curves ") == {
            "srk", "plot_curves"}

    def test_sections_from_config_unknown_dropped_loudly(self, caplog):
        with caplog.at_level(logging.WARNING, logger="app.report"):
            out = sections_from_config("srk,bogus_section")
        assert out == {"srk"}
        assert any("bogus_section" in r.message for r in caplog.records)


class TestSrkUncertaintyAndVerdict:
    def test_uncertainty_suffixes_per_value(self):
        """Asymmetric ± per metric — a swapped key would show up."""
        lines = build_report_lines(
            "EL84", "X",
            srk={"s": 11.0, "r": 38.0, "k": 418.0,
                 "uncertainty": {"s_rel": 0.02, "r_rel": 0.031,
                                 "k_rel": 0.04}})
        txt = _text(lines)
        assert "\t11.0 ±2 %\t" in txt
        assert "\t38.0 ±3 %\t" in txt
        assert "\t418 ±4 %\t" in txt

    def test_no_uncertainty_no_suffix(self):
        txt = _text(build_report_lines(
            "EL84", "X", srk={"s": 11.0, "r": 38.0, "k": 418.0}))
        assert "±" not in txt

    @pytest.mark.parametrize("locale", _localized_report_locales())
    def test_verdict_translated_in_localized_report(self, locale):
        q = QualityReport(98.0, 102.0, None, VERDICT_GOOD, score=100.0)
        tr = translator_for(locale)
        txt = _text(build_report_lines("EL84", "X", quality=q, tr=tr))
        # Expected rendering comes from the locale file, not literals.
        verdict_loc = tr("report.Verdict_Good")
        assert verdict_loc != "report.Verdict_Good"     # key resolved
        verdict_line = tr("report.Verdict_line", verdict=verdict_loc,
                          score="100", parts="")
        # up to the list of what gave the verdict (either paren form:
        # CJK locales use fullwidth brackets)
        assert re.split(r"[(（]", verdict_line)[0] in txt
        assert VERDICT_GOOD not in txt

    def test_unknown_verdict_stays_visible(self):
        """A new engine verdict without an i18n key must not vanish."""
        q = QualityReport(98.0, 102.0, None, "Mystery", score=100.0)
        txt = _text(build_report_lines("EL84", "X", quality=q))
        assert "Mystery" in txt


class TestPointsCurvesWidget:
    def test_groups_and_sorted_ua(self, qapp):
        from app.exports.pictures import _points_curves_widget
        # two Ug1 levels, interleaved and unsorted in Ua on purpose
        pts = [
            {"ua": 200.0, "ug1": -2.0, "ia": 5.0},
            {"ua": 100.0, "ug1": -4.0, "ia": 1.0},
            {"ua": 100.0, "ug1": -2.0, "ia": 3.0},
            {"ua": 200.0, "ug1": -4.0, "ia": 2.0},
        ]
        w = _points_curves_widget(pts, title="L01")
        items = w.plotItem.listDataItems()
        assert len(items) == 2                     # one curve per Ug1
        for item in items:
            x, _y = item.getData()
            assert list(x) == sorted(x)            # Ua ascending

    @staticmethod
    def _family(screen_of) -> list:
        """Two grid levels at four anode voltages; ``screen_of(ua, ug1)`` —
        the screen reading of a point."""
        return [{"ua": ua, "ug1": ug1, "ia": ua / 50.0 - ug1,
                 "ug2": screen_of(ua, ug1)}
                for ug1 in (-4.0, -2.0)
                for ua in (100.0, 150.0, 200.0, 250.0)]

    def test_a_screen_tied_to_the_anode_makes_no_curves_of_its_own(
            self, qapp):
        """It reads another voltage at every point: grouped by it, each
        point is a curve of one — a picture of axes alone."""
        from app.exports.pictures import _points_curves_widget
        tied = self._family(lambda ua, ug1: ua + 0.3)
        widget = _points_curves_widget(tied, own_screen=False)
        drawn = [item.getData()[0] for item in
                 widget.plotItem.listDataItems()]
        assert [list(x) for x in drawn] == 2 * [
            [100.0, 150.0, 200.0, 250.0]]

    def test_an_absent_screen_makes_no_curves_either(self, qapp):
        """The channel of a screen that is not there reads its offset,
        a count apart from point to point."""
        from app.exports.pictures import _points_curves_widget
        triode = self._family(
            lambda ua, ug1: 0.33 if ua in (150.0, 250.0) else 0.0)
        widget = _points_curves_widget(triode, own_screen=False)
        assert [len(item.getData()[0]) for item in
                widget.plotItem.listDataItems()] == [4, 4]

    def test_the_levels_of_an_own_screen_are_curves_of_their_own(
            self, qapp):
        from app.exports.pictures import _points_curves_widget
        pentode = (self._family(lambda ua, ug1: 150.0)
                   + self._family(lambda ua, ug1: 250.0))
        widget = _points_curves_widget(pentode)
        assert [len(item.getData()[0]) for item in
                widget.plotItem.listDataItems()] == [4, 4, 4, 4]

    def test_the_readings_of_a_level_make_one_curve(self, qapp):
        """The tester reads one setting a hundredth of a volt here and there:
        told by the reading, a curve fell into pieces."""
        from app.exports.pictures import _group_overlay_widget, _points_curves_widget
        wandering = [dict(point, ug1=point["ug1"] - (0.04 if point["ua"] < 200.0 else 0.03))
                     for screen in (150.0, 250.0)
                     for point in self._family(
                         lambda ua, _ug1: screen - (0.4 if ua > 120.0 else 0.3))]
        widget = _points_curves_widget(wandering)
        assert [len(item.getData()[0]) for item in
                widget.plotItem.listDataItems()] == [4, 4, 4, 4]
        at_one_screen = [point for point in wandering if point["ug2"] < 200.0]
        curves, _samples = _curves_and_samples(_group_overlay_widget([Member("L1", at_one_screen)]))
        assert [len(curve.getData()[0]) for curve in curves] == [4, 4]

    def _named(self, widget) -> dict:
        """The names of the curves as the picture shows them: the text and
        the colour of each at the end of its curve."""
        from app.exports.pictures import _laid_out_for_print
        from app.plotting.curve_labels import lay_out_labels_of
        with _laid_out_for_print(widget.plotItem):
            widget.plotItem.layout.activate()
            lay_out_labels_of(widget.plotItem)
            shown = widget.plotItem.curve_labels_layout.shown()
            room = widget.plotItem.getViewBox().sceneBoundingRect()
            for label in shown:
                assert room.contains(label.sceneBoundingRect()), label.toPlainText()
        return {label.curve_end: (label.toPlainText(), label.color.name())
                for label in shown}

    def test_every_curve_is_named_at_its_end_and_every_screen_in_the_legend(self, qapp):
        """Seventy curves of eight colours in turn, and not a word on the
        picture of what any of them is."""
        from app.exports.pictures import _points_curves_widget
        # (the currents of an EL84 at the two screens, 20 mA apart)
        points = [dict(point, ia=point["ia"] + (20.0 if screen > 200.0 else 0.0))
                  for screen in (150.0, 250.0) for point in self._family(lambda _ua, _ug1: screen)]
        widget = _points_curves_widget(points)
        legend = widget.plotItem.legend
        colours = {label.text: sample.item.opts["pen"].color().name()
                   for sample, label in legend.items}
        assert list(colours) == ["Ug2 150 V", "Ug2 250 V"]
        assert len(set(colours.values())) == 2
        named = self._named(widget)
        ends = {(ug1, screen): (250.0, 250.0 / 50.0 - ug1 + (20.0 if screen > 200.0 else 0.0))
                for ug1 in (-4.0, -2.0) for screen in (150.0, 250.0)}
        # the uppermost of a screen says the screen too (no colour on a
        # black-and-white print)
        assert named == {
            ends[-4.0, 150.0]: ("−4 V · 150 V", colours["Ug2 150 V"]),
            ends[-2.0, 150.0]: ("−2 V", colours["Ug2 150 V"]),
            ends[-4.0, 250.0]: ("−4 V · 250 V", colours["Ug2 250 V"]),
            ends[-2.0, 250.0]: ("−2 V", colours["Ug2 250 V"])}

    def test_a_single_screen_is_named_by_the_title(self, qapp):
        from app.exports.pictures import _points_curves_widget
        widget = _points_curves_widget(self._family(lambda _ua, _ug1: 250.0), title="L01")
        assert widget.plotItem.titleLabel.text == "L01 · Ug2 250 V"
        assert widget.plotItem.legend is None
        assert {text for text, _colour in self._named(widget).values()} == {"−2 V", "−4 V"}
        tied = _points_curves_widget(self._family(lambda ua, _ug1: ua), "L01", own_screen=False)
        assert tied.plotItem.titleLabel.text == "L01"

    def test_the_picture_is_drawn_the_way_it_is_asked_for(
            self, qapp, monkeypatch):
        import app.exports.pictures as pictures
        asked: list = []
        real = pictures._points_curves_widget

        def spy(points, title="", view=None, own_screen=True, run=None):
            asked.append(own_screen)
            return real(points, title, view, own_screen, run)

        monkeypatch.setattr(pictures, "_points_curves_widget", spy)
        points = self._family(lambda ua, ug1: ua)
        pictures.render_points_pixmap(points, own_screen=False)
        pictures.render_points_pixmap(points)
        assert asked == [False, True]

    def test_render_at_print_width(self, qapp):
        from app.exports.pictures import render_points_pixmap
        pm = render_points_pixmap(
            [{"ua": 1.0, "ug1": -1.0, "ia": 1.0},
             {"ua": 2.0, "ug1": -1.0, "ia": 2.0}])
        from app.exports.pictures import _PLOT_EXPORT_WIDTH_PX
        assert pm.width() == _PLOT_EXPORT_WIDTH_PX


def _overlay_members():
    return [
        Member("L01", [{"ua": 100.0, "ug1": -2.0, "ia": 3.0},
                       {"ua": 200.0, "ug1": -2.0, "ia": 5.0},
                       {"ua": 100.0, "ug1": -4.0, "ia": 1.0},
                       {"ua": 200.0, "ug1": -4.0, "ia": 2.0}]),
        Member("L07", [{"ua": 100.0, "ug1": -2.0, "ia": 2.9},
                       {"ua": 200.0, "ug1": -2.0, "ia": 4.8}]),
    ]


def _dense_members(count: int = 2, points: int = 31):
    """Lamps scanned on one grid: a curve of ``points`` points each."""
    return [Member(f"L{n}", [{"ua": 10.0 * step, "ug1": -2.0,
                              "ia": 1.0 + n + 0.1 * step}
                             for step in range(points)])
            for n in range(count)]


def _curves_and_samples(widget):
    """``(curves, legend samples)`` of an overlay: a sample holds no
    points."""
    def drawn(item) -> bool:
        xs = item.getData()[0]
        return xs is not None and len(xs) > 0

    items = widget.plotItem.listDataItems()
    return ([item for item in items if drawn(item)],
            [item for item in items if not drawn(item)])


def _double_triode(levels, strength: float = 1.0) -> list:
    """A scan of a section of an ECC82 of this strength: the grid is read some
    hundredths of a volt below the level it was set to, a count apart from
    point to point."""
    return [{"ua": ua, "ug1": level - 0.04 + 0.01 * (at % 2), "ug2": 0.0,
             "ia": strength * 0.68 * max(0.0, ua / 17.0 + level) ** 1.5}
            for level in levels for at, ua in enumerate((100.0, 150.0, 200.0, 250.0))]


def _voltages_told(widget) -> dict:
    """The labels a reader of the picture of a document sees: by the voltage
    named, the colour it stands in and the end of the curve it is of."""
    from app.exports.pictures import render_plot_pixmap
    render_plot_pixmap(widget)
    shown = widget.plotItem.curve_labels_layout.shown()
    return {label.toPlainText(): (label.color.name(), *label.curve_end)
            for label in sorted(shown, key=lambda label: label.toPlainText())}


def _named(level: float) -> str:
    """A grid voltage as a curve of a document is named by it."""
    return curve_end_label(level, detail=LABEL_DETAIL_UNIT)


class TestTheCurvesOfADocumentNameTheirGridVoltages:
    """Tubes scanned at grid voltages of their own lie on one plot, and nothing
    on it said so: the one that had been opened further read as the stronger."""

    def test_one_label_for_the_curves_of_one_voltage(self, qapp) -> None:
        import pyqtgraph as pg

        from app.exports.pictures import _INK, _group_overlay_widget
        widget = _group_overlay_widget([
            Member("L01", _double_triode((-8.0, -4.0))),
            Member("L07", _double_triode((-6.0, -4.0), 1.01))])
        curves, samples = _curves_and_samples(widget)
        first, second = (sample.opts["pen"].color().name() for sample in samples)
        assert len(curves) == 4                         # (a count of the reading makes no curve)
        told = _voltages_told(widget)
        assert {text: colour for text, (colour, _ua, _ia) in told.items()} == {
            _named(-8.0): first, _named(-6.0): second, _named(-4.0): pg.mkColor(_INK).name()}
        # ... at the end of the higher of the curves of that voltage
        _colour, ua, ia = told[_named(-4.0)]
        assert (ua, ia) == (250.0, pytest.approx(max(point["ia"] for point in _double_triode((-4.0,), 1.01))))

    def test_and_each_curve_of_one_measurement_its_own(self, qapp) -> None:
        from app.exports.pictures import _points_curves_widget
        widget = _points_curves_widget(_double_triode((-8.0, -6.0, -4.0)), own_screen=False)
        curves = widget.plotItem.listDataItems()
        told = _voltages_told(widget)
        assert list(told) == sorted(_named(level) for level in (-8.0, -6.0, -4.0))
        by_end = {curve.getData()[1][-1]: curve.opts["pen"].color().name() for curve in curves}
        assert len(by_end) == 3 and {ia: colour for colour, _ua, ia in told.values()} == by_end

    def test_they_have_room_beyond_the_last_anode_voltage(self, qapp) -> None:
        from app.exports.pictures import _points_curves_widget
        widget = _points_curves_widget(_double_triode((-8.0, -4.0)), own_screen=False)
        assert widget.plotItem.vb.viewRange()[0][1] > 250.0


def _marked(item) -> list:
    """The indices of the points of a curve that carry a marker."""
    return [index for index, size in enumerate(item.opts["symbolSize"])
            if size]


class TestGroupOverlayWidget:
    def test_one_color_per_lamp_with_legend(self, qapp):
        """UX fix: the certificate plot shows ONLY the group's lamps —
        one color per lamp, all its curves in that color."""
        from app.exports.pictures import _group_overlay_widget
        w = _group_overlay_widget(_overlay_members())
        curves, samples = _curves_and_samples(w)
        assert len(curves) == 3         # 2 curves lamp A + 1 curve lamp B
        pens = [item.opts["pen"] for item in curves]
        assert pens[0] == pens[1]       # lamp A curves share one color
        assert pens[0] != pens[2]       # lamp B differs
        # a lamp is named once, by a legend line of its own
        assert [item.opts.get("name") for item in samples] == ["L01", "L07"]
        assert {item.opts.get("name") for item in curves} == {None}
        assert [item.opts["pen"] for item in samples] == [pens[0], pens[2]]

    def test_a_lamp_is_named_as_it_is_written(self, qapp):
        from app.exports.pictures import _group_overlay_widget
        members = [member._replace(label=f"L1 Ua<{volts}") for member, volts in zip(_overlay_members(), (200, 300))]
        assert names_in_the_legend(_group_overlay_widget(members)) == ["L1 Ua<200", "L1 Ua<300"]

    def _two_lamps(self):
        from app.exports.pictures import _group_overlay_widget
        widget = _group_overlay_widget(_overlay_members())
        return widget, _curves_and_samples(widget)[0]

    def test_a_grid_voltage_is_named_once_for_all_the_lamps(self, qapp):
        """The curves of a pair lie side by side: a name for each of them
        would be the same name twice, and it is of no one lamp."""
        from app.exports.pictures import _INK, _group_overlay_widget, render_plot_pixmap
        first = [{"ua": 25.0 * step, "ug1": ug1, "ia": 6.0 + ug1 + step}
                 for ug1 in (-4.0, -2.0) for step in range(9)]
        members = [Member("L01", first),
                   Member("L07", [dict(p, ug1=p["ug1"] - 0.03, ia=1.02 * p["ia"]) for p in first])]
        widget = _group_overlay_widget(members)
        render_plot_pixmap(widget)
        shown = widget.plotItem.curve_labels_layout.shown()
        assert {label.toPlainText(): label.curve_end for label in shown} == {
            "−4 V": (200.0, pytest.approx(10.2)), "−2 V": (200.0, pytest.approx(12.24))}
        assert {label.color.name() for label in shown} == {pg_color_name(_INK)}

    @pytest.mark.parametrize("other", [
        lambda p: dict(p, ia=0.6 * p["ia"]), lambda p: dict(p, ua=0.6 * p["ua"])],
        ids=["a weak lamp", "one scanned to a lower voltage"])
    def test_curves_that_end_apart_have_a_name_each(self, qapp, other):
        """The names stood at the strong lamp alone, and the curve of the weak
        one at -9 V ended beside the "-10" of the other: 21 mA beside 27."""
        from app.exports.pictures import _group_overlay_widget, render_plot_pixmap
        first = [{"ua": 25.0 * step, "ug1": ug1, "ia": 6.0 + 2.0 * ug1 + 5.0 * step}
                 for ug1 in (-3.0, -1.0) for step in range(9)]
        widget = _group_overlay_widget([Member("L01", first), Member("L07", [other(p) for p in first])])
        render_plot_pixmap(widget)
        curves, _samples = _curves_and_samples(widget)
        ends = {(float(curve.getData()[0][-1]), float(curve.getData()[1][-1])): curve.opts["pen"].color().name()
                for curve in curves}
        shown = widget.plotItem.curve_labels_layout.shown()
        assert len(ends) == 4 and {label.curve_end: label.color.name() for label in shown} == ends
        assert sorted(label.toPlainText() for label in shown) == ["−1 V", "−1 V", "−3 V", "−3 V"]

    def test_the_lamps_are_told_apart_without_colour(self, qapp):
        """The certificate is printed: on a black-and-white print two
        colours come out as one grey. Each lamp has a line style and a
        marker shape of its own."""
        from PySide6.QtCore import Qt

        from app.exports.pictures import _OVERLAY_LINE_WIDTH
        from lm19.plot_style import (
            DEFAULT_LINE_WIDTH,
            SERIES_MARKER_SIZE,
            SERIES_MARKERS,
        )
        _widget, items = self._two_lamps()
        styles = [item.opts["pen"].style() for item in items]
        assert styles == [Qt.PenStyle.SolidLine, Qt.PenStyle.SolidLine,
                          Qt.PenStyle.DashLine]
        assert [item.opts["symbol"] for item in items] == [
            SERIES_MARKERS[0], SERIES_MARKERS[0], SERIES_MARKERS[1]]
        # a short curve carries a marker at each of its points
        assert [list(item.opts["symbolSize"]) for item in items] == [
            [SERIES_MARKER_SIZE] * 2] * 3
        # a marker in the colour of its lamp, a line that shows on paper
        for item in items:
            color = item.opts["pen"].color().name()
            assert pg_color_name(item.opts["symbolBrush"]) == color
            assert pg_color_name(item.opts["symbolPen"]) == color
            assert item.opts["pen"].widthF() == max(
                DEFAULT_LINE_WIDTH, _OVERLAY_LINE_WIDTH) > 1.0

    def test_the_curves_stand_on_a_grid(self, qapp):
        widget, _items = self._two_lamps()
        ctrl = widget.plotItem.ctrl
        assert ctrl.xGridCheck.isChecked() and ctrl.yGridCheck.isChecked()

    def test_the_legend_shows_the_line_of_each_lamp(self, qapp):
        from app.plotting.legend import TubeSample
        from lm19.plot_style import SERIES_MARKER_SIZE, SERIES_MARKERS
        widget, _curves = self._two_lamps()
        samples = _curves_and_samples(widget)[1]
        legend = widget.plotItem.legend
        assert legend.sampleType is TubeSample
        assert [(sample.item, label.text)
                for sample, label in legend.items] == [
            (samples[0], "L01"), (samples[1], "L07")]
        # the sample draws the marker of its lamp, at its size
        assert [s.scatter.opts["symbol"] for s in samples] == list(
            SERIES_MARKERS[:2])
        assert {s.scatter.opts["size"] for s in samples} == {
            SERIES_MARKER_SIZE}

    def test_a_dense_curve_carries_a_few_markers(self, qapp):
        """A marker at every point of a dense scan hides the lines."""
        from app.exports.pictures import (
            _OVERLAY_MARKERS_PER_CURVE,
            _group_overlay_widget,
        )
        from lm19.plot_style import SERIES_MARKER_SIZE
        curves, _ = _curves_and_samples(
            _group_overlay_widget(_dense_members()))
        for curve in curves:
            sizes = list(curve.opts["symbolSize"])
            assert set(sizes) == {0, SERIES_MARKER_SIZE}
            assert (_OVERLAY_MARKERS_PER_CURVE <= len(_marked(curve))
                    <= _OVERLAY_MARKERS_PER_CURVE + 2)

    def test_the_markers_of_two_lamps_stand_at_points_of_their_own(
            self, qapp):
        """The lamps are scanned on one grid: markers at the same points
        would sit on one another."""
        from app.exports.pictures import _group_overlay_widget
        first, second = _curves_and_samples(
            _group_overlay_widget(_dense_members()))[0]
        assert not set(_marked(first)) & set(_marked(second))

    @pytest.mark.parametrize("asked,expected_step", [(1, 6), (10, 10)])
    def test_the_markers_stand_as_far_apart_as_asked_or_farther(
            self, qapp, asked, expected_step):
        from app.exports.pictures import _overlay_marker_sizes
        marked = [index for index, size in enumerate(
            _overlay_marker_sizes(31, 0, 2, 7, asked)) if size]
        assert marked == list(range(0, 31, expected_step))

    def test_the_legend_stands_above_the_curves(self, qapp):
        """The top of the current axis is raised by the room the legend
        takes: the legend does not lie on the curves."""
        from app.exports.pictures import _group_overlay_widget
        members = _dense_members()
        highest = max(p["ia"] for one in members for p in one.points)
        widget = _group_overlay_widget(members)
        top = widget.plotItem.getViewBox().viewRange()[1][1]
        assert top > highest * 1.15
        assert top < highest * 2.0, "the curves keep most of the plot"

    def test_a_legend_too_tall_is_left_on_the_curves(self, qapp):
        from app.exports.pictures import _group_overlay_widget
        members = _dense_members(count=24)
        highest = max(p["ia"] for one in members for p in one.points)
        widget = _group_overlay_widget(members)
        vb = widget.plotItem.getViewBox()
        vb.updateAutoRange()
        assert vb.viewRange()[1][1] < highest * 1.15

    def test_the_lines_of_the_legend_go_in_two_columns(self, qapp):
        from app.exports.pictures import _group_overlay_widget
        widget = _group_overlay_widget(_dense_members(count=4))
        assert widget.plotItem.legend.columnCount == 2

    @pytest.mark.parametrize("render,builder,argument", [
        ("render_group_overlay_pixmap", "_group_overlay_widget",
         _overlay_members()),
        ("render_points_pixmap", "_points_curves_widget",
         _overlay_members()[0].points),
    ])
    def test_the_plot_of_a_picture_is_let_go(self, qapp, monkeypatch,
                                             render, builder, argument):
        """An off-screen plot made for a picture is closed once
        pictured, not left to the garbage collector."""
        import app.exports.pictures as pictures
        made = []
        real = getattr(pictures, builder)

        def recorded(*args, **kwargs):
            made.append(real(*args, **kwargs))
            return made[-1]

        monkeypatch.setattr(pictures, builder, recorded)
        import shiboken6
        from PySide6.QtCore import QEvent

        pm = getattr(pictures, render)(argument)
        assert pm.width() == pictures._PLOT_EXPORT_WIDTH_PX
        (widget,) = made
        assert widget.plotItem is None, "a closed plot has no plot item"
        # and Qt deletes it at its next turn
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        assert not shiboken6.isValid(widget)

    def test_a_plot_whose_picture_failed_is_let_go_too(self, qapp,
                                                       monkeypatch):
        import app.exports.pictures as pictures
        made = []
        real = pictures._group_overlay_widget

        def recorded(*args, **kwargs):
            made.append(real(*args, **kwargs))
            return made[-1]

        def broken(widget):
            raise RuntimeError("no picture")

        monkeypatch.setattr(pictures, "_group_overlay_widget", recorded)
        monkeypatch.setattr(pictures, "render_plot_pixmap", broken)
        with pytest.raises(RuntimeError):
            pictures.render_group_overlay_pixmap(_overlay_members())
        assert made[0].plotItem is None

    def test_a_legend_too_wide_for_two_columns_keeps_one(self, qapp):
        from app.exports.pictures import _group_overlay_widget
        members = [one._replace(label="a lamp with a very long name of its own " * 2 + str(n))
                   for n, one in enumerate(_dense_members())]
        widget = _group_overlay_widget(members)
        assert widget.plotItem.legend.columnCount == 1


class TestADocumentPictureFollowsTheView:
    """The pictures a document draws itself take what the user chose in
    the "View" window."""

    @staticmethod
    def _view(**changes):
        from dataclasses import replace

        from lm19.plot_look import PlotLook, ViewDefaults
        look_fields = {f.name for f in fields(PlotLook)}
        look = replace(PlotLook(), **{k: v for k, v in changes.items()
                                      if k in look_fields})
        return replace(ViewDefaults(), look=look, **{
            k: v for k, v in changes.items() if k not in look_fields})

    def _curves(self, **changes):
        from app.exports.pictures import _group_overlay_widget
        widget = _group_overlay_widget(_dense_members(), view=self._view(
            **changes))
        return widget, _curves_and_samples(widget)

    def test_the_names_of_the_curves(self, qapp):
        from app.exports.pictures import _points_curves_widget
        from app.plotting.curve_labels import lay_out_labels_of
        points = [{"ua": 25.0 * step, "ug1": -2.0, "ia": 1.0 + step} for step in range(9)]
        for widget, expected in (
                (self._curves(label_detail=LABEL_DETAIL_NAMED)[0], "Ug1 −2 V"),
                (_points_curves_widget(points, view=self._view(
                    label_detail=LABEL_DETAIL_NAMED)), "Ug1 −2 V")):
            layout = widget.plotItem.curve_labels_layout
            assert {label.text for label in layout.asked_for()} == {expected}
            # (their places are found for texts of the size they are written in)
            lay_out_labels_of(widget.plotItem)
            sizes = {(label.face.font_pt, label.item.textItem.font().pointSize()) for label in layout._looking() if label.item}
            assert len(sizes) == 1 and len(set(*sizes)) == 1
        for widget in (self._curves(labels=False)[0],
                       _points_curves_widget(points, view=self._view(labels=False))):
            assert getattr(widget.plotItem, "curve_labels_layout", None) is None

    def test_the_size_of_the_markers(self, qapp):
        widget, (curves, samples) = self._curves(marker_size=11)
        assert {size for curve in curves
                for size in curve.opts["symbolSize"]} == {0, 11}
        assert {s.scatter.opts["size"] for s in samples} == {11}

    @pytest.mark.parametrize("asked,drawn", [(3.0, 3.0), (0.5, None)])
    def test_the_width_of_the_lines_but_never_a_hairline(self, qapp, asked,
                                                         drawn):
        from app.exports.pictures import _OVERLAY_LINE_WIDTH
        _widget, (curves, samples) = self._curves(line_width=asked)
        expected = drawn if drawn is not None else _OVERLAY_LINE_WIDTH
        assert {item.opts["pen"].widthF()
                for item in curves + samples} == {expected}

    def test_hollow_markers(self, qapp):
        from lm19.plot_style import MARKER_OUTLINE_WIDTH
        _widget, (curves, samples) = self._curves(marker_hollow=True)
        for item in curves:
            assert item.opts["symbolBrush"] is None
            outline = item.opts["symbolPen"]
            assert outline.widthF() == MARKER_OUTLINE_WIDTH
            assert outline.color().name() == item.opts["pen"].color().name()
        for sample in samples:
            assert sample.scatter.opts["brush"].style() == (
                Qt.BrushStyle.NoBrush)

    def test_filled_markers_by_default(self, qapp):
        _widget, (_curves, samples) = self._curves()
        for sample in samples:
            assert sample.scatter.opts["brush"].style() != (
                Qt.BrushStyle.NoBrush)

    def test_the_colours_of_the_tubes(self, qapp):
        from lm19.plot_look import TUBE_PALETTE_GREY, TUBE_PALETTES
        _widget, (curves, _samples) = self._curves(
            tube_palette=TUBE_PALETTE_GREY)
        grey = TUBE_PALETTES[TUBE_PALETTE_GREY]
        assert [pg_color_name(curve.opts["pen"].color())
                for curve in curves] == [pg_color_name(c) for c in grey[:2]]

    def test_markers_as_far_apart_as_the_user_set(self, qapp):
        from lm19.plot_look import MARKER_EVERY_MAX
        _widget, (curves, _samples) = self._curves(
            marker_every=MARKER_EVERY_MAX)
        steps = {b - a for curve in curves
                 for a, b in zip(_marked(curve), _marked(curve)[1:])}
        assert steps == {MARKER_EVERY_MAX}

    def test_the_density_of_the_grid(self, qapp):
        from lm19.plot_look import GRID_ALPHAS, GRID_OFF, GRID_STRONG
        strong, _ = self._curves(grid=GRID_STRONG)
        assert strong.plotItem.ctrl.gridAlphaSlider.value() == round(
            GRID_ALPHAS[GRID_STRONG] * 255)
        off, _ = self._curves(grid=GRID_OFF)
        ctrl = off.plotItem.ctrl
        assert not ctrl.xGridCheck.isChecked()
        assert not ctrl.yGridCheck.isChecked()

    def test_the_size_of_the_text(self, qapp):
        from lm19.plot_style import PLOT_FONT_PT_MAX
        widget, _ = self._curves(font_pt=PLOT_FONT_PT_MAX)
        for name in ("left", "bottom"):
            axis = widget.getAxis(name)
            assert axis.style["tickFont"].pointSize() == PLOT_FONT_PT_MAX
            assert axis.labelStyle["font-size"] == f"{PLOT_FONT_PT_MAX}pt"
        legend = widget.plotItem.legend
        assert legend.labelTextSize() == f"{PLOT_FONT_PT_MAX}pt"

    def test_the_picture_of_one_lamp_follows_it_too(self, qapp):
        from app.exports.pictures import _points_curves_widget
        from lm19.plot_look import TUBE_PALETTE_GREY, TUBE_PALETTES
        points = [{"ua": 10.0 * step, "ug1": -1.0 * level, "ia": step}
                  for level in (1, 2) for step in range(5)]
        widget = _points_curves_widget(points, view=self._view(
            line_width=2.5, tube_palette=TUBE_PALETTE_GREY))
        items = widget.plotItem.listDataItems()
        grey = TUBE_PALETTES[TUBE_PALETTE_GREY]
        assert {item.opts["pen"].widthF() for item in items} == {2.5}
        assert {pg_color_name(item.opts["pen"].color())
                for item in items} == {pg_color_name(c) for c in grey[:2]}

    @pytest.mark.parametrize("builder", ["overlay", "one lamp"])
    def test_a_document_is_drawn_in_black_on_white(self, qapp, builder,
                                                   monkeypatch):
        """Whatever colours the plots of the program are set to."""
        import pyqtgraph as pg

        from app.exports.pictures import (
            _group_overlay_widget,
            _points_curves_widget,
        )
        monkeypatch.setitem(pg.CONFIG_OPTIONS, "background", "k")
        monkeypatch.setitem(pg.CONFIG_OPTIONS, "foreground", "w")
        widget = (_group_overlay_widget(_dense_members(), title="pair")
                  if builder == "overlay" else _points_curves_widget(
                      _dense_members()[0].points, title="one"))
        white, black = pg_color_name("w"), pg_color_name("k")
        assert widget.backgroundBrush().color().name() == white
        for name in ("left", "bottom"):
            axis = widget.getAxis(name)
            assert axis.pen().color().name() == black
            assert axis.textPen().color().name() == black
        if builder == "overlay":
            assert pg_color_name(
                widget.plotItem.legend.labelTextColor()) == black


def pg_color_name(color) -> str:
    import pyqtgraph as pg
    return pg.mkColor(color).name()


class TestPointsCurvesGrid:
    def test_the_curves_of_one_lamp_stand_on_a_grid(self, qapp):
        from app.exports.pictures import _points_curves_widget
        widget = _points_curves_widget(
            [{"ua": 1.0, "ug1": -1.0, "ia": 1.0},
             {"ua": 2.0, "ug1": -1.0, "ia": 2.0}])
        ctrl = widget.plotItem.ctrl
        assert ctrl.xGridCheck.isChecked() and ctrl.yGridCheck.isChecked()


class TestScanSettingsContent:
    def test_ranges_and_heater(self):
        txt = _text(_full_lines())
        # the moment of the measurement, to the minute and without "T"
        assert "morning_run" in txt and "2026-07-10 15:30" in txt
        assert "2026-07-10T" not in txt
        assert "Ua 0…300 V, step 10 V" in txt
        assert f"Ug1 {MINUS_SIGN}20…0 V, step 2 V" in txt
        assert "; Ug2 250 V" in txt            # pentode mode → Ug2 part
        assert "Uh 6.3 V" in txt and "Ih 0.76 A" in txt

    def test_track_mode_has_no_ug2_part(self):
        """A screen tied to the anode is said in words, never by the
        code of the mode, and has no range of its own."""
        meta = json.loads(json.dumps(_SCAN_META))
        meta["scan"]["ug2_mode"] = TOPOLOGY_TRIODE_CONNECTED
        lines = build_report_lines("EL84", "X",
                                   scan_meta=meta, sections=None)
        txt = _text(lines)
        assert TOPOLOGY_TRIODE_CONNECTED not in txt
        assert "Ug2 = Ua + 0 V" in txt
        assert "Ug2 250" not in txt


# ----------------------------------------------------------------------
# Language
# ----------------------------------------------------------------------


class TestReportLanguage:
    def test_available_locales_discovers_shipped_files(self):
        locs = available_locales()
        assert "en" in locs              # default locale must ship
        assert len(locs) >= 2            # at least one translation ships

    def test_new_locale_file_is_picked_up_automatically(self, tmp_path,
                                                        monkeypatch):
        """Dropping xx.json into locales/ must surface the language with
        zero code changes (config-only language contract)."""
        src = i18n_setup._LOCALES_DIR
        shutil.copy(src / "en.json", tmp_path / "en.json")
        (tmp_path / "xx.json").write_text(
            json.dumps({"report": {"Title": "XX-Report: %{tube}"}}),
            encoding="utf-8")
        monkeypatch.setattr(i18n_setup, "_LOCALES_DIR", tmp_path)
        i18n_setup._locale_data.cache_clear()
        try:
            assert "xx" in available_locales()
            tr = translator_for("xx")
            assert tr("report.Title", tube="EL84") == "XX-Report: EL84"
            # missing keys fall back to English
            assert tr("report.Scan_points", n=3) == "Points measured: 3"
        finally:
            i18n_setup._locale_data.cache_clear()

    @pytest.mark.parametrize("locale", _localized_report_locales())
    def test_localized_report_lines(self, locale):
        tr = translator_for(locale)
        txt = _text(_full_lines(tr=tr))
        # Expected renderings come from the locale file, not literals.
        title = tr("report.Title", tube="EL84")
        assert title != "report.Title" and title in txt
        english = translator_for("en")
        for key in ("report.Col_measured", "report.Col_nominal"):
            assert tr(key) != key and tr(key) != english(key)
            assert f"\t{tr(key)}\t" in txt         # the table heading
        verdict_line = tr("report.Verdict_line",
                          verdict=tr("report.Verdict_Good"), score="100",
                          parts="")
        # Split on either paren form: CJK locales use fullwidth brackets.
        assert re.split(r"[(（]", verdict_line)[0] in txt

    @pytest.mark.parametrize("locale", _localized_report_locales())
    def test_translator_does_not_touch_global_t(self, locale):
        translator_for(locale)("report.Title", tube="X")
        assert t("report.Title", tube="Y") == "Tube Test Report: Y"

    @pytest.mark.parametrize("locale", _localized_report_locales())
    def test_locale_override_scoped_and_restored(self, locale):
        from i18n_setup import locale_override
        loc_title = translator_for(locale)("report.Title", tube="X")
        assert loc_title != t("report.Title", tube="X")  # differs from en
        with locale_override(locale):
            assert t("report.Title", tube="X") == loc_title
        assert t("report.Title", tube="X").startswith("Tube Test")

    @pytest.mark.parametrize("locale", _localized_report_locales())
    def test_locale_override_restores_on_exception(self, locale):
        from i18n_setup import locale_override
        with pytest.raises(RuntimeError):
            with locale_override(locale):
                raise RuntimeError("boom")
        assert t("report.Title", tube="X").startswith("Tube Test")


# ----------------------------------------------------------------------
# Options dialog
# ----------------------------------------------------------------------


def _dlg(qapp, available=None, sections=None):
    return ReportOptionsDialog(
        None,
        available=available or {},
        sections=SECTION_IDS if sections is None else sections,
    )


class TestReportOptionsDialog:
    def test_unavailable_section_disabled_with_reason(self, qapp):
        dlg = _dlg(qapp, available={"distortion": "report.Na_no_analysis"})
        cb = dlg._boxes["distortion"]
        assert not cb.isEnabled() and not cb.isChecked()
        assert cb.toolTip() == t("report.Na_no_analysis")

    def test_disabled_checkbox_cannot_smuggle_section(self, qapp):
        dlg = _dlg(qapp, available={"distortion": "report.Na_no_analysis"})
        dlg._boxes["distortion"].setChecked(True)  # bypass the UI guard
        assert "distortion" not in dlg.selected_sections()

    def test_presets(self, qapp):
        dlg = _dlg(qapp, sections=set())
        for btn_ids, expected in (
            ({s.sid for s in REPORT_SECTIONS}, SECTION_IDS),
            (set(BRIEF_SECTION_IDS), BRIEF_SECTION_IDS),
        ):
            dlg._apply_preset(btn_ids)
            assert dlg.selected_sections() == set(expected)

    def test_preset_skips_disabled_boxes(self, qapp):
        dlg = _dlg(qapp, available={"srk": "report.Na_no_srk"},
                   sections=set())
        dlg._apply_preset({s.sid for s in REPORT_SECTIONS})
        assert "srk" not in dlg.selected_sections()

    def test_no_language_selector_in_ui(self, qapp):
        """Contract: the report language comes from the
        config ONLY — the dialog must not offer a selector."""
        from PySide6.QtWidgets import QComboBox
        dlg = _dlg(qapp)
        assert not dlg.findChildren(QComboBox)
        assert not hasattr(dlg, "language_combo")

    def test_every_interactive_widget_has_tooltip(self, qapp):
        from PySide6.QtWidgets import QAbstractButton, QComboBox
        dlg = _dlg(qapp)
        victims = dlg.findChildren(QAbstractButton) + dlg.findChildren(QComboBox)
        missing = [w for w in victims
                   if not w.toolTip() and w.text() not in ("OK", "Cancel")]
        assert not missing, [w.text() for w in missing]


class _FakeDialog:
    """Duck-typed stand-in capturing ask_report_options wiring."""

    accepted = True
    result_sections = {"srk"}
    result_dont_ask = False
    result_bw_print = False
    instances: list = []

    def __init__(self, parent, *, available, sections, specs=None,
                 bw_print=None):
        self.available = available
        self.init_sections = sections
        self.specs = specs
        self.init_bw_print = bw_print
        type(self).instances.append(self)

    def bw_print(self):
        return type(self).result_bw_print

    def exec(self):
        return (QDialog.DialogCode.Accepted if type(self).accepted
                else QDialog.DialogCode.Rejected)

    def selected_sections(self):
        return set(type(self).result_sections)

    def dont_ask(self):
        return type(self).result_dont_ask


@pytest.fixture()
def fake_dialog():
    _FakeDialog.accepted = True
    _FakeDialog.result_sections = {"srk"}
    _FakeDialog.result_dont_ask = False
    _FakeDialog.result_bw_print = False
    _FakeDialog.instances = []
    return _FakeDialog


class TestAskReportOptions:
    def test_config_ask_false_skips_dialog_and_clips(self, qapp):
        cfg = AppConfig(report_ask=False,
                        report_sections="srk,distortion,plot_curves")
        opts = ask_report_options(
            None, {"distortion": "report.Na_no_analysis"}, cfg,
            dialog_cls=None)  # any instantiation would raise
        assert opts == ReportOptions(sections={"srk", "plot_curves"},
                                     language="en")

    def test_dialog_result_remembered_for_session(self, qapp, fake_dialog):
        loc = _localized_report_locales()[0]
        cfg = AppConfig(report_language=loc)
        first = ask_report_options(None, {}, cfg, dialog_cls=fake_dialog)
        # language comes from the CONFIG, never from the dialog
        assert first.sections == {"srk"} and first.language == loc
        second = ask_report_options(None, {}, cfg, dialog_cls=fake_dialog)
        assert second.sections == {"srk"}
        # dialog opened both times (don't-ask not set), preseeded from session
        assert len(fake_dialog.instances) == 2
        assert fake_dialog.instances[1].init_sections == {"srk"}

    def test_a_part_one_lamp_could_not_fill_is_there_for_the_next(self, qapp, monkeypatch):
        """Its box stood unticked, for there was nothing to choose; that was
        taken for a choice, and the part was in no report until the restart."""
        monkeypatch.setattr(ReportOptionsDialog, "exec", lambda _dialog: QDialog.DialogCode.Accepted)
        cfg = AppConfig()
        whole = ask_report_options(None, {}, cfg).sections
        reset_session()
        lacking = {"srk": "report.Na_no_srk", "distortion": "report.Na_no_analysis"}
        assert ask_report_options(None, lacking, cfg).sections == whole - set(lacking)
        assert ask_report_options(None, {}, cfg).sections == whole > set(lacking)

    def test_a_part_that_was_turned_down_stays_so(self, qapp, monkeypatch):
        """... through a report that could not have it, too."""
        turned_down = {"quality"}

        def turn_down(dialog):
            for sid in turned_down:
                dialog._boxes[sid].setChecked(False)
            return QDialog.DialogCode.Accepted

        cfg = AppConfig()
        monkeypatch.setattr(ReportOptionsDialog, "exec", turn_down)
        whole = ask_report_options(None, {}, cfg).sections
        assert "quality" not in whole
        monkeypatch.setattr(ReportOptionsDialog, "exec", lambda _dialog: QDialog.DialogCode.Accepted)
        ask_report_options(None, {"quality": "report.Na_no_srk", "srk": "report.Na_no_srk"}, cfg)
        assert ask_report_options(None, {}, cfg).sections == whole

    def test_dont_ask_makes_next_export_silent(self, qapp, fake_dialog):
        fake_dialog.result_dont_ask = True
        cfg = AppConfig()
        ask_report_options(None, {}, cfg, dialog_cls=fake_dialog)
        opts = ask_report_options(None, {}, cfg, dialog_cls=None)
        assert opts.sections == {"srk"} and opts.language == "en"
        assert len(fake_dialog.instances) == 1


class TestResolveReportLanguage:
    def test_configured_language_used(self):
        from app.report_options_dialog import resolve_report_language
        loc = _localized_report_locales()[0]
        assert resolve_report_language(AppConfig(report_language=loc)) == loc

    def test_empty_config_defaults_to_english(self, caplog):
        from app.report_options_dialog import resolve_report_language
        with caplog.at_level(logging.WARNING,
                             logger="app.report_options_dialog"):
            assert resolve_report_language(AppConfig()) == "en"
        assert not caplog.records          # documented default — no noise

    def test_unknown_language_falls_back_loudly(self, caplog):
        """Contract: a config typo → English + log WARNING."""
        from app.report_options_dialog import resolve_report_language
        with caplog.at_level(logging.WARNING,
                             logger="app.report_options_dialog"):
            out = resolve_report_language(AppConfig(report_language="xx_np"))
        assert out == "en"
        assert any("xx_np" in r.message for r in caplog.records)

    def test_cancel_returns_none_and_keeps_session(self, qapp, fake_dialog):
        fake_dialog.accepted = False
        cfg = AppConfig(report_sections="quality")
        assert ask_report_options(None, {}, cfg,
                                  dialog_cls=fake_dialog) is None
        fake_dialog.accepted = True
        nxt = ask_report_options(None, {}, cfg, dialog_cls=fake_dialog)
        assert fake_dialog.instances[-1].init_sections == {"quality"}
        assert nxt is not None


class TestForABlackAndWhitePrinter:
    """The plots of a scan report may be drawn for a black-and-white
    printer: a checkbox of the options dialog, there only for a caller
    that can redraw its plots."""

    LOCALES_DIR = Path(__file__).resolve().parents[1] / "locales"

    def test_the_dialog_has_no_checkbox_unless_offered(self, qapp):
        dlg = _dlg(qapp)
        assert dlg.bw_print_cb is None
        assert dlg.bw_print() is False

    @pytest.mark.parametrize("state", [False, True])
    def test_the_checkbox_opens_in_the_state_given(self, qapp, state):
        dlg = ReportOptionsDialog(None, available={}, sections=SECTION_IDS,
                                  bw_print=state)
        box = dlg.bw_print_cb
        assert box.isChecked() is state and dlg.bw_print() is state
        box.setChecked(not state)
        assert dlg.bw_print() is (not state)
        assert box.text() == t("report.Dlg_bw_print") != "report.Dlg_bw_print"
        assert box.toolTip() == t("report.Tip_bw_print") != (
            "report.Tip_bw_print")
        # ... and it stands in the dialog, not beside it
        assert dlg.isAncestorOf(box)

    def test_every_locale_has_its_texts(self):
        files = sorted(self.LOCALES_DIR.glob("*.json"))
        assert files
        for path in files:
            texts = json.loads(path.read_text(encoding="utf-8"))["report"]
            assert texts["Dlg_bw_print"].strip(), path.name
            # the hint names the config key of the permanent default
            assert "report_bw_print" in texts["Tip_bw_print"], path.name

    def test_the_default_is_off(self):
        assert AppConfig().report_bw_print is False

    @pytest.mark.parametrize("default", [False, True])
    def test_the_checkbox_starts_from_the_config(self, qapp, fake_dialog,
                                                 default):
        cfg = AppConfig(report_bw_print=default)
        ask_report_options(None, {}, cfg, dialog_cls=fake_dialog,
                           bw_print_offered=True)
        assert fake_dialog.instances[-1].init_bw_print is default

    @pytest.mark.parametrize("chosen", [False, True])
    def test_the_choice_comes_back_with_the_options(self, qapp, fake_dialog,
                                                    chosen):
        fake_dialog.result_bw_print = chosen
        opts = ask_report_options(
            None, {}, AppConfig(report_bw_print=not chosen),
            dialog_cls=fake_dialog, bw_print_offered=True)
        assert opts.bw_print is chosen

    def test_a_caller_that_does_not_offer_it_never_gets_it(self, qapp,
                                                           fake_dialog):
        fake_dialog.result_bw_print = True
        cfg = AppConfig(report_bw_print=True)
        opts = ask_report_options(None, {}, cfg, dialog_cls=fake_dialog)
        assert fake_dialog.instances[-1].init_bw_print is None
        assert opts.bw_print is False
        # ... nor on the silent path
        silent = ask_report_options(
            None, {}, AppConfig(report_ask=False, report_bw_print=True),
            dialog_cls=None, session_key="other")
        assert silent.bw_print is False

    @pytest.mark.parametrize("default", [False, True])
    def test_a_silent_export_follows_the_config(self, qapp, default):
        cfg = AppConfig(report_ask=False, report_bw_print=default)
        opts = ask_report_options(None, {}, cfg, dialog_cls=None,
                                  bw_print_offered=True)
        assert opts.bw_print is default

    def test_the_choice_is_remembered_for_the_session(self, qapp,
                                                      fake_dialog):
        cfg = AppConfig()
        fake_dialog.result_bw_print = True
        fake_dialog.result_dont_ask = True
        ask_report_options(None, {}, cfg, dialog_cls=fake_dialog,
                           bw_print_offered=True)
        # the next export is silent and keeps the choice
        silent = ask_report_options(None, {}, cfg, dialog_cls=None,
                                    bw_print_offered=True)
        assert silent.bw_print is True
        assert len(fake_dialog.instances) == 1

    def test_the_dialog_reopens_with_the_last_choice(self, qapp,
                                                     fake_dialog):
        cfg = AppConfig()
        fake_dialog.result_bw_print = True
        ask_report_options(None, {}, cfg, dialog_cls=fake_dialog,
                           bw_print_offered=True)
        ask_report_options(None, {}, cfg, dialog_cls=fake_dialog,
                           bw_print_offered=True)
        assert [dlg.init_bw_print for dlg in fake_dialog.instances] == [
            False, True]

    def test_a_caller_that_does_not_offer_it_leaves_the_memory(
            self, qapp, fake_dialog):
        cfg = AppConfig()
        fake_dialog.result_bw_print = True
        ask_report_options(None, {}, cfg, dialog_cls=fake_dialog,
                           bw_print_offered=True)
        fake_dialog.result_bw_print = False
        ask_report_options(None, {}, cfg, dialog_cls=fake_dialog)
        ask_report_options(None, {}, cfg, dialog_cls=fake_dialog,
                           bw_print_offered=True)
        assert fake_dialog.instances[-1].init_bw_print is True

    def test_each_kind_of_report_remembers_its_own(self, qapp, fake_dialog):
        cfg = AppConfig()
        fake_dialog.result_bw_print = True
        ask_report_options(None, {}, cfg, dialog_cls=fake_dialog,
                           bw_print_offered=True)
        ask_report_options(None, {}, cfg, dialog_cls=fake_dialog,
                           bw_print_offered=True, session_key="other")
        assert fake_dialog.instances[-1].init_bw_print is False


# ----------------------------------------------------------------------
# Call-site: chosen options must reach the generator
# ----------------------------------------------------------------------


class TestExportPdfOptionsCallsite:
    def test_sections_and_language_reach_generator(self, qapp, tmp_path,
                                                   monkeypatch):
        import app.exports.pdf as pdf
        import app.report as report_mod

        captured: dict = {}
        monkeypatch.setattr(report_mod, "generate_pdf_report",
                            lambda **kw: captured.update(kw))
        monkeypatch.setattr(
            pdf.QFileDialog, "getSaveFileName",
            staticmethod(lambda *a, **k: (str(tmp_path / "o.pdf"), "")))
        monkeypatch.setattr(pdf.QMessageBox, "information",
                            staticmethod(lambda *a, **k: None))

        doc_locale = _localized_report_locales()[0]
        cfg = AppConfig(report_ask=False, report_language=doc_locale,
                        report_sections="srk,distortion,plot_curves")
        pdf.export_pdf(
            parent=None, points=[{"ua": 1.0}], tube_type="EL84",
            lamp_id="X", lamp=None, srk_results=[{"s": 1.0, "r": 2.0,
                                                  "k": 3.0}],
            stage=None,  # no stage of a working line to describe
            plot_widget=QWidget(), config=cfg, scan_meta=None,
        )
        # distortion clipped by availability despite the config CSV
        assert captured["sections"] == {"srk", "plot_curves"}
        assert captured["language"] == doc_locale
        assert captured["transfer_image"] is None

    @staticmethod
    def _export_with(monkeypatch, tmp_path, cfg, print_look,
                     picture=None) -> list:
        """Export a report of two plots; what happened, in order."""
        import app.exports.pdf as pdf
        import app.report as report_mod

        events: list = []

        def take(widget):
            events.append("picture")
            return (picture or QPixmap)()

        monkeypatch.setattr(pdf, "render_plot_pixmap", take)
        monkeypatch.setattr(report_mod, "generate_pdf_report",
                            lambda **kw: events.append("report"))
        monkeypatch.setattr(
            pdf.QFileDialog, "getSaveFileName",
            staticmethod(lambda *a, **k: (str(tmp_path / "o.pdf"), "")))
        monkeypatch.setattr(pdf.QMessageBox, "information",
                            staticmethod(lambda *a, **k: None))
        monkeypatch.setattr(
            pdf.QMessageBox, "critical",
            staticmethod(lambda *a, **k: events.append("failed")))

        def look():
            return print_look(events)

        pdf.export_pdf(
            parent=None, points=[{"ua": 1.0}], tube_type="EL84",
            lamp_id="X", lamp=None, srk_results=[],
            plot_widget=QWidget(), transfer_widget=QWidget(), config=cfg,
            print_look=look if print_look is not None else None)
        return events

    @staticmethod
    @contextmanager
    def _print_look(events: list):
        events.append("for print")
        try:
            yield
        finally:
            events.append("as before")

    def test_the_pictures_are_taken_inside_the_print_look(
            self, qapp, tmp_path, monkeypatch):
        cfg = AppConfig(report_ask=False, report_bw_print=True,
                        report_sections="plot_curves,plot_transfer")
        assert self._export_with(monkeypatch, tmp_path, cfg,
                                 self._print_look) == [
            "for print", "picture", "picture", "as before", "report"]

    def test_the_plots_are_left_alone_when_not_asked(
            self, qapp, tmp_path, monkeypatch):
        cfg = AppConfig(report_ask=False, report_bw_print=False,
                        report_sections="plot_curves,plot_transfer")
        assert self._export_with(monkeypatch, tmp_path, cfg,
                                 self._print_look) == [
            "picture", "picture", "report"]

    def test_a_caller_without_a_print_look_exports_as_before(
            self, qapp, tmp_path, monkeypatch):
        cfg = AppConfig(report_ask=False, report_bw_print=True,
                        report_sections="plot_curves,plot_transfer")
        assert self._export_with(monkeypatch, tmp_path, cfg, None) == [
            "picture", "picture", "report"]

    def test_the_plots_are_put_back_when_a_picture_fails(
            self, qapp, tmp_path, monkeypatch):
        def broken():
            raise RuntimeError("no picture")

        cfg = AppConfig(report_ask=False, report_bw_print=True,
                        report_sections="plot_curves,plot_transfer")
        assert self._export_with(monkeypatch, tmp_path, cfg,
                                 self._print_look, picture=broken) == [
            "for print", "picture", "as before", "failed"]

    @pytest.mark.parametrize("offered", [False, True])
    def test_the_dialog_is_told_whether_the_choice_is_offered(
            self, qapp, monkeypatch, offered):
        import app.exports.pdf as pdf
        import app.report_options_dialog as rod

        asked: dict = {}
        monkeypatch.setattr(
            rod, "ask_report_options",
            lambda *a, **k: asked.update(k))
        monkeypatch.setattr(pdf.QMessageBox, "critical",
                            staticmethod(lambda *a, **k: None))
        pdf.export_pdf(
            parent=None, points=[{"ua": 1.0}], tube_type="EL84",
            lamp_id="X", lamp=None, srk_results=[],
            plot_widget=QWidget(), config=AppConfig(),
            print_look=(lambda: nullcontext()) if offered else None)
        assert asked["bw_print_offered"] is offered

    def test_cancelled_options_dialog_aborts_export(self, qapp, monkeypatch):
        import app.exports.pdf as pdf
        import app.report_options_dialog as rod

        monkeypatch.setattr(rod, "ask_report_options",
                            lambda *a, **k: None)
        saves = []
        monkeypatch.setattr(
            pdf.QFileDialog, "getSaveFileName",
            staticmethod(lambda *a, **k: saves.append(a) or ("", "")))
        pdf.export_pdf(parent=None, points=[{"ua": 1.0}], tube_type="EL84",
                      lamp_id="X", lamp=None, srk_results=[],
                      plot_widget=QWidget(),
                      config=AppConfig())
        assert not saves, "file dialog shown after options cancel"


# ----------------------------------------------------------------------
# Image gating + print-resolution render
# ----------------------------------------------------------------------


def _tall_pixmap() -> QPixmap:
    pm = QPixmap(300, 2400)
    pm.fill()
    return pm


class TestImageSections:
    def test_transfer_section_off_drops_its_page(self, qapp, tmp_path):
        # a picture taller than the room left starts a page of its own:
        # the text, then a page per picture
        for sections, pages in ((SECTION_IDS, 3),
                                (SECTION_IDS - {"plot_transfer"}, 2)):
            out = tmp_path / f"img_{pages}.pdf"
            generate_pdf_report(
                path=str(out), tube_type="EL84", lamp_id="X",
                plot_image=_tall_pixmap(), transfer_image=_tall_pixmap(),
                sections=set(sections),
            )
            doc = QPdfDocument()
            assert doc.load(str(out)) == QPdfDocument.Error.None_
            assert doc.pageCount() == pages


class TestRenderPlotPixmap:
    def test_plotwidget_renders_at_print_width(self, qapp):
        import pyqtgraph as pg
        from app.exports.pictures import _PLOT_EXPORT_WIDTH_PX, render_plot_pixmap
        w = pg.PlotWidget()
        w.resize(400, 300)
        w.plotItem.plot([0.0, 1.0, 2.0], [0.0, 1.0, 4.0])
        pm = render_plot_pixmap(w)
        assert pm.width() == _PLOT_EXPORT_WIDTH_PX

    @pytest.mark.parametrize("shape", [(1400, 280), (300, 700), (640, 480)])
    def test_every_plot_is_pictured_in_one_proportion(self, qapp, shape):
        """A plot that is a strip in its window, or stands upright, comes
        out in the proportion of a report picture — and gets its own
        shape back."""
        import pyqtgraph as pg
        from app.exports.pictures import (
            _PLOT_EXPORT_WIDTH_PX,
            PRINT_PLOT_SIZE,
            render_plot_pixmap,
        )
        w = pg.PlotWidget()
        w.resize(*shape)
        w.plotItem.plot([0.0, 1.0, 2.0], [0.0, 1.0, 4.0])
        w.show()
        qapp.processEvents()
        try:
            laid_out = w.plotItem.geometry()
            pm = render_plot_pixmap(w)
            assert pm.width() == _PLOT_EXPORT_WIDTH_PX
            assert pm.width() / pm.height() == pytest.approx(
                PRINT_PLOT_SIZE[0] / PRINT_PLOT_SIZE[1], rel=0.01)
            assert w.plotItem.geometry() == laid_out
            assert (w.width(), w.height()) == shape
        finally:
            w.close()

    def test_a_plot_that_is_not_shown_is_pictured_the_same(self, qapp):
        """The transfer plot of a report stands on a tab that is not the
        current one."""
        import pyqtgraph as pg
        from PySide6.QtWidgets import QTabWidget
        from app.exports.pictures import PRINT_PLOT_SIZE, render_plot_pixmap
        tabs = QTabWidget()
        front, back = pg.PlotWidget(), pg.PlotWidget()
        for plot in (front, back):
            plot.plotItem.plot([0.0, 1.0, 2.0], [0.0, 1.0, 4.0])
        tabs.addTab(front, "front")
        tabs.addTab(back, "back")
        tabs.resize(1400, 300)
        tabs.show()
        qapp.processEvents()
        try:
            for plot in (front, back):
                pm = render_plot_pixmap(plot)
                assert pm.width() / pm.height() == pytest.approx(
                    PRINT_PLOT_SIZE[0] / PRINT_PLOT_SIZE[1], rel=0.01)
        finally:
            tabs.close()

    def test_a_failed_picture_leaves_the_plot_as_it_was(self, qapp,
                                                        monkeypatch, caplog):
        import pyqtgraph as pg
        import pyqtgraph.exporters as exporters
        from app.exports.pictures import render_plot_pixmap

        class Broken:
            def __init__(self, item):
                pass

            def parameters(self):
                return {}

            def export(self, **kwargs):
                raise RuntimeError("no picture")

        w = pg.PlotWidget()
        w.resize(900, 200)
        w.show()
        qapp.processEvents()
        try:
            laid_out = w.plotItem.geometry()
            assert laid_out.width() == pytest.approx(900, abs=40)
            monkeypatch.setattr(exporters, "ImageExporter", Broken)
            with caplog.at_level(logging.WARNING, logger="app.exports.pictures"):
                pm = render_plot_pixmap(w)
            assert w.plotItem.geometry() == laid_out
            # falls back to a grab, and says so
            assert pm.size() == w.grab().size()
            assert any("falling back to grab" in r.getMessage()
                       for r in caplog.records)
        finally:
            w.close()

    def test_a_plot_never_painted_is_pictured_the_same_twice(self, qapp):
        """An axis learns the width of its tick texts while painted: the
        first picture of a fresh plot must not be drawn with margins of
        a guess that the second one no longer has."""
        import pyqtgraph as pg
        from app.exports.pictures import render_plot_pixmap
        w = pg.PlotWidget()
        w.resize(640, 480)
        w.plotItem.plot([0.0, 1.0, 2.0], [0.0, 1.0, 4.0])
        first = render_plot_pixmap(w).toImage()
        second = render_plot_pixmap(w).toImage()
        assert first == second

    def test_a_settled_plot_is_pictured_once(self, qapp, monkeypatch):
        """The picture is taken again only while painting it moves the
        parts of the plot."""
        import pyqtgraph as pg
        import pyqtgraph.exporters as exporters
        from app.exports.pictures import render_plot_pixmap
        taken = []
        real = exporters.ImageExporter.export

        def counted(self, *args, **kwargs):
            taken.append(1)
            return real(self, *args, **kwargs)

        monkeypatch.setattr(exporters.ImageExporter, "export", counted)
        w = pg.PlotWidget()
        w.resize(640, 480)
        w.plotItem.plot([0.0, 1.0, 2.0], [0.0, 1.0, 4.0])
        render_plot_pixmap(w)
        assert len(taken) > 1, "a fresh plot settles through its picture"
        taken.clear()
        render_plot_pixmap(w)
        assert len(taken) == 1

    def test_a_plot_that_never_settles_is_pictured_a_few_times(
            self, qapp, monkeypatch, caplog):
        import pyqtgraph as pg
        import pyqtgraph.exporters as exporters
        import app.exports.pictures as pictures
        taken = []
        real = exporters.ImageExporter.export

        def restless(self, *args, **kwargs):
            axis = self.item.getAxis("left")
            taken.append(axis.width())
            axis.setWidth(axis.width() + 3.0)
            return real(self, *args, **kwargs)

        monkeypatch.setattr(exporters.ImageExporter, "export", restless)
        w = pg.PlotWidget()
        w.resize(640, 480)
        w.plotItem.plot([0.0, 1.0, 2.0], [0.0, 1.0, 4.0])
        with caplog.at_level(logging.WARNING, logger="app.exports.pictures"):
            pm = pictures.render_plot_pixmap(w)
        assert len(taken) == pictures._SETTLE_PASSES
        assert pm.width() == pictures._PLOT_EXPORT_WIDTH_PX
        assert any("kept moving" in r.message for r in caplog.records)
        assert not any("falling back to grab" in r.message
                       for r in caplog.records)

    def test_the_curve_labels_take_their_places_for_the_picture(
            self, qapp, monkeypatch):
        """Labels laid out for the shape of the window would stand on
        one another, or off their curves, in a picture of another
        shape: they are laid out anew for the size of the picture."""
        import pyqtgraph as pg
        import pyqtgraph.exporters as exporters
        from app.exports.pictures import PRINT_PLOT_SIZE, render_plot_pixmap
        from app.plotting.curve_labels import CurveLabels

        w = pg.PlotWidget()
        w.resize(1400, 300)
        w.plotItem.plot([0.0, 100.0], [0.0, 10.0])
        labels = CurveLabels(w)
        made = [labels.add(100.0, 10.0 - n, f"-{n}", "k") for n in range(4)]

        def places() -> list:
            return [(round(label.pos().x(), 6), round(label.pos().y(), 6))
                    for label in made]

        labels.lay_out()
        in_the_window = places()
        seen: dict = {"settled": []}
        real = exporters.ImageExporter.export

        def looked(self, *args, **kwargs):
            pictured = places()
            labels.lay_out()        # a layout made now moves nothing
            seen["settled"].append(places() == pictured)
            seen["pictured"] = pictured
            size = self.item.geometry().size()
            seen["size"] = (size.width(), size.height())
            return real(self, *args, **kwargs)

        monkeypatch.setattr(exporters.ImageExporter, "export", looked)
        render_plot_pixmap(w)
        assert seen["size"] == PRINT_PLOT_SIZE
        assert seen["settled"] and all(seen["settled"])
        assert seen["pictured"] != in_the_window

    def test_a_plot_without_curve_labels_is_pictured_as_it_is(self, qapp):
        import pyqtgraph as pg
        from app.plotting.curve_labels import lay_out_labels_of
        w = pg.PlotWidget()
        # vacuity-ok: a plot without curve labels is left alone
        lay_out_labels_of(w.plotItem)

    def test_the_size_of_a_picture_is_landscape(self):
        from app.exports.pictures import PRINT_PLOT_SIZE
        width, height = PRINT_PLOT_SIZE
        # two of them stand on an upright page under their captions
        assert 1.5 <= width / height <= 1.8

    def test_an_empty_picture_falls_back_loudly(self, qapp, monkeypatch, caplog):
        """The exporter gives a picture with nothing in it: the window's
        own grab is taken, and that is said."""
        import pyqtgraph as pg
        from PySide6.QtGui import QImage
        import app.exports.pictures as pictures
        w = pg.PlotWidget()
        w.resize(400, 300)
        w.plotItem.plot([0.0, 1.0, 2.0], [0.0, 1.0, 4.0])
        monkeypatch.setattr(pictures, "_settled_picture", lambda exporter, item: QImage())
        with caplog.at_level(logging.WARNING, logger="app.exports.pictures"):
            pm = pictures.render_plot_pixmap(w)
        assert pm.size() == w.grab().size()
        assert any("returned a null image" in r.getMessage()
                   for r in caplog.records)

    def test_non_plot_widget_falls_back_loudly(self, qapp, caplog):
        from app.exports.pictures import render_plot_pixmap
        w = QWidget()
        w.resize(120, 90)
        with caplog.at_level(logging.WARNING, logger="app.exports.pictures"):
            pm = render_plot_pixmap(w)
        assert not pm.isNull() and pm.size() == w.grab().size()
        assert any("falling back to grab" in r.message
                   for r in caplog.records)
