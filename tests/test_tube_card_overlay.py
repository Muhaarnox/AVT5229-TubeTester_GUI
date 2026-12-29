"""The user's scans laid over the reference model on the card's Models page:
the list and its rules, the table of readings, the notes, and the plot the
card draws from the scans ticked.

The scans are written into a temporary store from the reference Koren
model of EL84 (``tests/test_tube_reference_overlay.py`` builds them);
expected texts come from the locale with the values the test chose.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import List

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor

import app.tube_card_builder as tcb
import app.tube_card_overlay as tco
from app.tube_card_builder import MODEL_SIDE_PAGES, SIDE_SCANS, TubeCard
from app.tube_card_overlay import MU_G1G2, ScanOverlay, draw_overlay, scan_label
from app.tube_card_text import DOT_JOINER, MINUS, number_text
from app.ui_theme import COLOR_WARN_BG
from i18n_setup import t
from lm19.constants import MODEL_TYPE_KOREN, SRK_METHOD_MEASURED, TOPOLOGY_TRIODE_CONNECTED
from lm19.label_formats import tracked_screen_text
from lm19.plot_style import (
    MODEL_PLOT_POINT_COLOR,
    REFERENCE_LEVEL_COLORS,
    SERIES_MARKERS,
)
from lm19.tube_catalog import panel
from lm19.tube_reference_overlay import (
    CURVE_MIN_POINTS,
    MEASURED_DIFFERENCE_REL,
    OVERLAY_MAX,
    overlay_levels,
    read_user_scans,
    scan_curves,
)
from tests._plots import names_in_the_legend, texts_on
from tests._tube_fixtures import LIMITS
from tests.test_tube_reference_overlay import (
    CARD_UA,
    CARD_UG1,
    CARD_UG2,
    LEVELS,
    MODEL,
    _points,
    _record,
    _write,
)

pytestmark = pytest.mark.usefixtures("qapp")


@pytest.fixture()
def store(stores) -> Path:
    return stores / "measurements" / "EL84"


@pytest.fixture()
def scans(store) -> List[Path]:
    """Newest first: a pentode scan reading low by a fifth, one as the model,
    one with the screen on the anode, an unreadable file, two more pentodes."""
    paths = [
        _write(store, "L6__2026-08-06T10_00_00__low.json", points=_points(scale=0.8),
               srk={"s": 12.1, "r": 36.0, "k": 435.6}),
        _write(store, "L5__2026-08-05T10_00_00__model.json", points=_points(),
               srk={"s": 11.0, "r": 40.0, "k": 440.0}, method=SRK_METHOD_MEASURED),
        _write(store, "L4__2026-08-04T10_00_00__tied.json", mode=TOPOLOGY_TRIODE_CONNECTED,
               points=_points(offset=0.0)),
        _write(store, "L3__2026-08-03T10_00_00__bad.json", raw="not json"),
        _write(store, "L2__2026-08-02T10_00_00__p2.json", points=_points()),
        _write(store, "L1__2026-08-01T10_00_00__p1.json", points=_points()),
    ]
    return paths


def _overlay(record=None) -> ScanOverlay:
    overlay = ScanOverlay()
    overlay.set_record(record or _record())
    overlay.ensure_read()
    return overlay


def _item(overlay: ScanOverlay, path: Path):
    for i in range(overlay.scan_list.count()):
        item = overlay.scan_list.item(i)
        if Path(item.data(Qt.ItemDataRole.UserRole)) == path:
            return item
    raise AssertionError(path)


def _enabled(item) -> bool:
    return bool(item.flags() & Qt.ItemFlag.ItemIsEnabled)


class TestTheList:
    def test_the_scans_are_read_when_the_page_is_shown(self, scans, monkeypatch):
        calls = []
        real = tco.read_user_scans
        monkeypatch.setattr(tco, "read_user_scans", lambda r: calls.append(r.key) or real(r))
        overlay = ScanOverlay()
        overlay.set_record(_record())
        assert calls == [] and overlay.scan_list.count() == 0
        overlay.show()
        assert calls == ["EL84"]
        overlay.ensure_read()
        assert calls == ["EL84"]                  # once per row
        overlay.close()

    def test_newest_first_each_with_its_time_tube_name_and_mode(self, scans):
        overlay = _overlay()
        texts = [overlay.scan_list.item(i).text() for i in range(overlay.scan_list.count())]
        assert [Path(overlay.scan_list.item(i).data(Qt.ItemDataRole.UserRole))
                for i in range(len(texts))] == scans
        assert texts[0].startswith("2026-08-06 10:00 ")
        assert "L6" in texts[0] and t("tubes.ov_mode_pentode") in texts[0]
        assert t("tubes.ov_mode_triode_connected") in texts[2]

    def test_an_unreadable_scan_cannot_be_ticked_and_says_why(self, scans):
        overlay = _overlay()
        bad = _item(overlay, scans[3])
        assert not _enabled(bad)
        # (in the words of the window: it quoted the parser)
        assert bad.text().endswith(t("tubes.ov_refused_unreadable", why=t("msg.File_not_json", line=1, column=1)))
        assert not overlay.tick(scans[3])

    def test_the_first_ticked_sets_the_mode(self, scans):
        overlay = _overlay()
        assert overlay.tick(scans[0])
        tied = _item(overlay, scans[2])
        assert not _enabled(tied) and tied.text().endswith(t("tubes.ov_refused_mode"))
        assert _enabled(_item(overlay, scans[1]))

    def test_the_ticked_come_first_and_at_most_four(self, scans):
        overlay = _overlay()
        for path in (scans[5], scans[4], scans[1]):
            assert overlay.tick(path)
        order = [Path(overlay.scan_list.item(i).data(Qt.ItemDataRole.UserRole))
                 for i in range(overlay.scan_list.count())]
        assert order[:3] == [scans[5], scans[4], scans[1]]
        assert overlay.tick(scans[0])
        assert len(overlay.ticked()) == OVERLAY_MAX
        others = [p for p in scans if p not in (scans[5], scans[4], scans[1], scans[0])]
        assert all(not _enabled(_item(overlay, p)) for p in others)
        assert _item(overlay, scans[2]).text().endswith(t("tubes.ov_refused_mode"))

    def test_a_click_ticks_and_unticks_and_a_refused_click_does_nothing(self, scans):
        overlay = _overlay()
        changes = []
        overlay.changed.connect(lambda: changes.append(len(overlay.ticked())))
        _item(overlay, scans[0]).setCheckState(Qt.CheckState.Checked)
        assert [s.file.path for s in overlay.ticked()] == [scans[0]] and changes == [1]
        _item(overlay, scans[2]).setCheckState(Qt.CheckState.Checked)   # another mode
        assert [s.file.path for s in overlay.ticked()] == [scans[0]] and changes == [1]
        assert _item(overlay, scans[2]).checkState() == Qt.CheckState.Unchecked
        _item(overlay, scans[0]).setCheckState(Qt.CheckState.Unchecked)
        assert overlay.ticked() == [] and changes == [1, 0]

    def test_a_tube_without_scans(self, store):
        overlay = _overlay()
        assert overlay.scans() == [] and overlay.head.text() == t("tubes.ov_none")


def _cells(overlay: ScanOverlay, row: int) -> List[str]:
    return [overlay.table.item(row, c).text() for c in range(overlay.table.columnCount())]


class TestTheTable:
    def test_the_card_alone_before_any_tick(self, scans):
        overlay = _overlay()
        assert overlay.table.rowCount() == 1
        assert _cells(overlay, 0)[0] == t("tubes.ov_card_row")
        assert overlay.note.text() == t("tubes.ov_note_tick", max=OVERLAY_MAX)

    def test_the_card_and_each_scan_against_it(self, scans):
        overlay = _overlay()
        overlay.tick(scans[0])
        card, low = _cells(overlay, 0), _cells(overlay, 1)
        expected = MODEL.ia(CARD_UA, CARD_UG1, CARD_UG2)
        assert card[3] == MU_G1G2 + "19"
        assert card[4] == t("tubes.ov_ia_card", ia="48", model=number_text(expected))
        scan = overlay.ticked()[0]
        assert low[0] == "L6" and overlay.table.item(1, 0).toolTip() == scan_label(scan)
        assert low[1] == t("tubes.cmp_change", value="12.1", change="+10")
        assert low[2] == t("tubes.cmp_change", value="36", change=MINUS + "10")
        assert low[3] == t("tubes.ov_mu_is_s_ri", mu="435.6")
        assert low[4] == t("tubes.ov_ia_scan", ia=number_text(0.8 * expected),
                           change=MINUS + "20")
        warn = QColor(COLOR_WARN_BG)
        assert overlay.table.item(1, 1).background().color() == warn
        assert overlay.table.item(1, 2).background().color() == warn
        assert overlay.table.item(1, 0).background().color() != warn

    def test_a_value_inside_the_marked_share_is_not_tinted(self, scans):
        overlay = _overlay()
        overlay.tick(scans[1])               # S and Ri as the card
        assert overlay.table.item(1, 1).background().color() != QColor(COLOR_WARN_BG)
        assert MEASURED_DIFFERENCE_REL > 0.0

    def test_the_notes_of_a_pentode_scan(self, scans):
        overlay = _overlay()
        overlay.tick(scans[0])
        overlay.tick(scans[1])
        note = overlay.note.text()
        methods = ", ".join(t(k) for k in ("tubes.ov_method_computed",
                                            "tubes.ov_method_measured"))
        assert t("tubes.ov_note_srk", methods=methods) in note
        assert t("tubes.ov_note_ia_screen", ua="250", ug1=MINUS + "7.3", ug2="250") in note
        for key in ("tubes.ov_note_mu", "tubes.ov_note_model"):
            assert t(key) in note
        assert t("tubes.ov_note_cut", min=CURVE_MIN_POINTS) in note

    def test_the_notes_with_the_screen_on_the_anode(self, scans):
        overlay = _overlay()
        last = len(tco.READING_COLUMNS) - 1
        assert overlay.table.horizontalHeaderItem(last).text() == t("tubes.ov_col_ia")
        overlay.tick(scans[2])
        note = overlay.note.text()
        assert t("tubes.ov_note_ia_ig2", ua="250", ug1=MINUS + "9.2") in note
        assert t("tubes.ov_note_mu") not in note
        assert overlay.table.rowCount() == 2
        # the current of the card is that of the anode and the screen together,
        # and so are the two beside it and the title over them
        assert overlay.table.horizontalHeaderItem(last).text() == t("tubes.ov_col_ia_ig2")
        both = MODEL.ia(250.0, -9.2, 250.0) + MODEL.ig2(250.0, -9.2, 250.0)
        assert _cells(overlay, 0)[last] == t("tubes.ov_ia_card", ia="34", model=number_text(both))
        _card, ((_scan, read),) = overlay.readings()
        assert read.ia == pytest.approx(both, rel=0.005)
        assert _cells(overlay, 1)[last] == t("tubes.ov_ia_scan", ia=number_text(read.ia), change="+0")

    def test_a_screen_kept_away_from_the_anode_has_no_card_to_stand_against(self, store):
        away = _write(store, "L1__2026-08-01T10_00_00__away.json", mode=TOPOLOGY_TRIODE_CONNECTED,
                      points=_points(offset=-50.0))
        tied = _write(store, "L2__2026-08-02T10_00_00__tied.json", mode=TOPOLOGY_TRIODE_CONNECTED,
                      points=_points(offset=0.0))
        overlay = _overlay()
        assert overlay.tick(away)
        screen = tracked_screen_text(-50.0)
        assert t("tubes.ov_note_screen_off", screen=screen) in overlay.note.text()
        assert overlay.table.rowCount() == 1
        assert _cells(overlay, 0)[-1] == t("tubes.ov_ia_no_point")
        refused = _item(overlay, tied)
        assert not _enabled(refused)
        assert refused.text().endswith(t("tubes.ov_refused_offset", screen=tracked_screen_text(0.0)))


def _scan_items(plot) -> list:
    return [i for i in plot.getPlotItem().listDataItems()
            if i.opts.get("symbol") in SERIES_MARKERS and i.xData is not None
            and len(i.xData) > 1]


def _model_items(plot) -> list:
    return [i for i in plot.getPlotItem().listDataItems()
            if i.opts.get("symbol") is None and i.xData is not None and len(i.xData) > 1]


class TestTheCardDrawsTheTicked:
    @pytest.fixture()
    def card(self, scans, tmp_path):
        record = _record()
        widget = TubeCard([record], panel(), dict(LIMITS), tmp_path)
        widget.set_record(record)
        widget.w.overlay.ensure_read()
        yield widget
        widget.close()

    def test_the_side_page_counts_the_scans(self, card):
        assert card.w.models_side.tabText(SIDE_SCANS) == t(MODEL_SIDE_PAGES[SIDE_SCANS][0],
                                                           count=34)

    def test_a_tick_redraws_the_plot_with_the_scans(self, card, scans, monkeypatch):
        calls = []
        real = tcb.draw_overlay
        monkeypatch.setattr(tcb, "draw_overlay", lambda plot, record, ticked, model, kind:
                            calls.append((record.key, [s.file.path for s in ticked], kind))
                            or real(plot, record, ticked, model, kind))
        card.w.overlay.tick(scans[0])
        assert calls == [("EL84", [scans[0]], MODEL_TYPE_KOREN)]
        assert len(_scan_items(card.w.model_plot)) == len(LEVELS)
        card.w.overlay.tick(scans[0], on=False)
        assert len(calls) == 1 and _scan_items(card.w.model_plot) == []
        assert _model_items(card.w.model_plot)       # the models around the tester's point

    @pytest.mark.parametrize("place, mode, screen", [
        (0, "tubes.ov_mode_pentode", CARD_UG2), (2, "tubes.ov_mode_triode_connected", None)])
    def test_the_line_under_the_table_is_of_what_is_drawn(self, card, scans, place, mode, screen):
        """"Ug2 = 250 V, Ug1 −2.5 … −12.5" stood under the curves of a scan with
        the screen on the anode."""
        alone = card.w.model_note.text()
        card.w.overlay.tick(scans[place])
        ends = dict(high=number_text(max(LEVELS)), low=number_text(min(LEVELS)))
        levels = (t("tubes.models_levels_triode", **ends) if screen is None
                  else t("tubes.models_levels", ug2=number_text(screen), **ends))
        assert card.w.model_note.text() == f"{t('tubes.models_of_scans', mode=t(mode))} {levels}"
        assert (f"Ug2 = {number_text(CARD_UG2)}" in alone) and alone != card.w.model_note.text()
        card.w.overlay.tick(scans[place], on=False)
        assert card.w.model_note.text() == alone
        card.w.overlay.tick(scans[place])
        card.set_record(None)
        assert card.w.model_note.text() == ""

    def test_another_row_drops_the_ticks(self, card, scans):
        card.w.overlay.tick(scans[0])
        card.set_record(None)
        assert card.w.overlay.ticked() == [] and card.w.overlay.scans() == []
        assert card.w.model_plot.getPlotItem().listDataItems() == []

    def test_the_files_are_left_as_they_were(self, card, scans):
        before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in scans}
        for path in (scans[0], scans[1]):
            card.w.overlay.tick(path)
        card.w.overlay.tick(scans[0], on=False)
        assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in scans} == before
        assert sorted(scans[0].parent.iterdir()) == sorted(scans)


class TestDrawOverlay:
    def test_the_model_on_the_levels_and_screen_of_the_first_scan(self, scans):
        import pyqtgraph as pg
        record = _record()
        ticked = [s for s in read_user_scans(record) if s.file.path in (scans[0], scans[1])]
        plot = pg.PlotWidget()
        draw_overlay(plot, record, ticked, MODEL, MODEL_TYPE_KOREN)
        models = _model_items(plot)
        assert len(models) == len(LEVELS)
        axis = models[0].xData
        expected = {level: np.clip(MODEL.ia_array(axis, level, CARD_UG2), 0.0, None)
                    for level in LEVELS}
        assert {level for level, curve in expected.items()
                if any(np.allclose(item.yData, curve) for item in models)} == set(LEVELS)
        scan_lines = _scan_items(plot)
        assert {i.opts["symbol"] for i in scan_lines} == set(SERIES_MARKERS[:2])
        assert len(scan_lines) == 2 * len(LEVELS)
        assert all(len(i.xData) == len(scan_curves(ticked[0])[LEVELS[0]]) for i in scan_lines)
        point = [i for i in plot.getPlotItem().listDataItems()
                 if i.opts.get("symbol") == "o" and i.xData is not None and len(i.xData) == 1]
        assert len(point) == 1
        assert float(point[0].yData[0]) == pytest.approx(MODEL.ia(CARD_UA, CARD_UG1, CARD_UG2))
        assert QColor(point[0].opts["symbolBrush"]) == QColor(MODEL_PLOT_POINT_COLOR)

    def test_a_half_of_a_double_tube_is_named_by_its_section(self, scans):
        """Both halves of one ECC82 were "L7 . scan" in the list and the legend."""
        scan = next(s for s in read_user_scans(_record()) if s.file.path == scans[0])
        alone, *of_two = (scan_label(dataclasses.replace(scan, section=section)) for section in (None, 1, 2))
        assert of_two == [alone.replace("L6", f"L6{DOT_JOINER}{section}", 1) for section in (1, 2)]

    def test_a_level_is_labelled_as_it_was_set(self, store):
        """The tester reads its grid six hundredths low: "-7.06" at the end of
        the curve that is "-7" everywhere else."""
        import pyqtgraph as pg
        path = _write(store, "L1__2026-08-01T10_00_00__low.json",
                      points=[dict(p, ih=0.76) for p in _points(levels=(-5.06, -7.06, -9.06))])
        ticked = [scan for scan in read_user_scans(_record()) if scan.file.path == path]
        plot = pg.PlotWidget()
        draw_overlay(plot, _record(), ticked, MODEL, MODEL_TYPE_KOREN)
        assert sorted(text.toPlainText() for text in texts_on(plot)) == sorted(map(number_text, (-5.0, -7.0, -9.0)))

    def test_a_scan_is_named_as_it_is_written(self, scans):
        import pyqtgraph as pg
        read = [s for s in read_user_scans(_record()) if s.file.path in scans[:2]]
        ticked = [dataclasses.replace(scan, title=f"Ua<{volts}") for scan, volts in zip(read, (200, 300))]
        plot = pg.PlotWidget()
        draw_overlay(plot, _record(), ticked, None, None)
        assert names_in_the_legend(plot) == [scan_label(scan) for scan in ticked]
        assert "Ua<200" in scan_label(ticked[0])

    def test_a_level_the_first_scan_lacks_has_a_colour_and_a_curve_of_its_own(self, store):
        """Scans of 1 V steps down to -5 V and down to -11 V laid together:
        everything below -5 V was drawn in the colour of -5 V."""
        import pyqtgraph as pg
        short = tuple(-float(v) for v in range(1, 6))
        # ... read a few hundredths of a volt beside the levels of the first
        long = tuple(-float(v) - 0.04 for v in range(1, 12))
        first = _write(store, "L1__2026-08-01T10_00_00__short.json", points=_points(levels=short))
        second = _write(store, "L2__2026-08-02T10_00_00__long.json", points=_points(levels=long))
        record = _record()
        by_path = {s.file.path: s for s in read_user_scans(record)}
        for order in ((first, second), (second, first)):
            plot = pg.PlotWidget()
            draw_overlay(plot, record, [by_path[p] for p in order], MODEL, MODEL_TYPE_KOREN)
            assert len(_model_items(plot)) == len(long)
            drawn = set()
            for item in _scan_items(plot):
                ua, ia = float(item.xData[0]), float(item.yData[0])
                level = min((*short, *long),
                            key=lambda v: abs(MODEL.ia(ua, v, CARD_UG2) - ia))
                index = round(-level) - 1          # -1 V is the first of the levels
                drawn.add(index)
                assert QColor(item.opts["symbolBrush"]) == QColor(
                    REFERENCE_LEVEL_COLORS[index % len(REFERENCE_LEVEL_COLORS)]), level
            assert drawn == set(range(len(long)))
        # neighbouring levels are told apart, and one setpoint of two scans is one
        levels = overlay_levels([by_path[first], by_path[second]])
        assert levels == pytest.approx([*short, *long[5:]])
        colours = [REFERENCE_LEVEL_COLORS[i % len(REFERENCE_LEVEL_COLORS)]
                   for i in range(len(levels))]
        assert all(a != b for a, b in zip(colours, colours[1:]))

    @pytest.mark.parametrize("first, second, together", [
        ((-1.0, -2.0), (-1.06, -1.95), 2),             # one setpoint read twice
        ((-1.0, -2.0), (-1.5, -2.5), 4),               # levels between levels
        ((-0.5, -1.0, -1.5), (-0.75, -1.5), 4),        # ... of a finer step too
        ((-5.0, -10.0), (-5.25, -10.35), 3)])          # no nearer than the supply scatters
    def test_when_two_levels_are_one(self, store, first, second, together):
        a = _write(store, "L1__2026-08-01T10_00_00__a.json", points=_points(levels=first))
        b = _write(store, "L2__2026-08-02T10_00_00__b.json", points=_points(levels=second))
        by_path = {s.file.path: s for s in read_user_scans(_record())}
        levels = overlay_levels([by_path[a], by_path[b]])
        assert len(levels) == together and levels == sorted(levels, reverse=True)
        assert set(first) <= {round(level, 6) for level in levels}
        assert overlay_levels([]) == []

    @staticmethod
    def _points_marked(record, ticked) -> int:
        import pyqtgraph as pg
        plot = pg.PlotWidget()
        draw_overlay(plot, record, ticked, MODEL, MODEL_TYPE_KOREN)
        return len([i for i in plot.getPlotItem().listDataItems()
                    if i.opts.get("symbol") == "o" and i.xData is not None
                    and len(i.xData) == 1])

    def test_the_testers_point_is_marked_only_on_curves_of_its_own_screen(self, store):
        # a scan taken at Ug2 200 V: the curves are drawn at 200 V, and the
        # card's point, rated at 250 V, is no point of theirs
        low = _write(store, "L1__2026-08-01T10_00_00__low_screen.json",
                     points=_points(screens=(200.0,)))
        same = _write(store, "L2__2026-08-02T10_00_00__same.json", points=_points())
        record = _record()
        scans = {s.file.path: s for s in read_user_scans(record)}
        assert self._points_marked(record, [scans[low]]) == 0
        assert self._points_marked(record, [scans[same]]) == 1
        overlay = _overlay()
        overlay.tick(low)
        off = t("tubes.ov_note_point_off", card="250", ug2="200")
        assert off in overlay.note.text()
        overlay.tick(low, False)
        overlay.tick(same)
        assert t("tubes.ov_note_point_off", card="250", ug2="250") not in overlay.note.text()

    def test_without_a_card_point_in_the_connection_a_scan_says_so(self, store):
        # a scan with the screen on the anode, and a card that gives no
        # triode-connected point: nothing to read at, not "out of reach"
        tied = _write(store, "L4__2026-08-04T10_00_00__tied.json",
                      mode=TOPOLOGY_TRIODE_CONNECTED, points=_points(offset=0.0))
        overlay = _overlay(_record(tied=None))
        assert overlay.tick(tied)
        table = overlay.table
        assert table.rowCount() == 1
        assert table.item(0, table.columnCount() - 1).text() == t("tubes.ov_ia_no_point")

    def test_without_a_model_only_the_scans(self, scans):
        import pyqtgraph as pg
        record = _record()
        ticked = [s for s in read_user_scans(record) if s.file.path == scans[0]]
        plot = pg.PlotWidget()
        draw_overlay(plot, record, ticked, None, None)
        assert _model_items(plot) == []
        assert len(_scan_items(plot)) == len(LEVELS)


class TestOpenInCompare:
    """The page hands its ticked scans to the Compare tab — where there is
    one: the picker window has none."""

    def test_it_is_not_offered_until_the_host_allows_it(self, scans):
        overlay = _overlay()
        assert overlay.open_button.isHidden()
        overlay.allow_opening()
        assert not overlay.open_button.isHidden()

    def test_it_needs_a_ticked_scan(self, scans):
        overlay = _overlay()
        assert not overlay.open_button.isEnabled()
        overlay.tick(scans[1])
        assert overlay.open_button.isEnabled()
        overlay.tick(scans[1], False)
        assert not overlay.open_button.isEnabled()

    def test_it_hands_over_the_tube_and_the_files_ticked(self, scans):
        overlay = _overlay()
        asked = []
        overlay.open_requested.connect(lambda tube, files: asked.append((tube, files)))
        for path in (scans[4], scans[0]):
            overlay.tick(path)
        overlay.open_button.click()
        assert asked == [("EL84", [scans[4], scans[0]])]

    def test_another_row_starts_without_any(self, scans):
        import dataclasses
        overlay = _overlay()
        overlay.tick(scans[0])
        overlay.set_record(dataclasses.replace(_record(), key="6SC7"))
        overlay.ensure_read()
        assert not overlay.open_button.isEnabled()
        # ... and the first one has forgotten them by then
        overlay.set_record(_record())
        overlay.ensure_read()
        assert overlay.ticked() == [] and not overlay.open_button.isEnabled()
        # the same when the row between was only passed by, its page not shown
        overlay.tick(scans[0])
        overlay.set_record(dataclasses.replace(_record(), key="6SC7"))
        overlay.set_record(_record())
        overlay.ensure_read()
        assert overlay.ticked() == []

    def test_the_same_row_filled_anew_keeps_them(self, scans):
        """What the tab does each time it is shown: the card is emptied and
        filled again."""
        overlay = _overlay()
        for path in (scans[4], scans[0]):
            overlay.tick(path)
        drawn = []
        overlay.changed.connect(lambda: drawn.append([s.file.path for s in overlay.ticked()]))
        scans[0].unlink()                # a file gone in between is not missed
        overlay.set_record(None)
        overlay.set_record(_record())
        assert overlay.ticked() == []    # nothing is read before the page is shown
        overlay.ensure_read()
        assert [s.file.path for s in overlay.ticked()] == [scans[4]]
        assert drawn == [[scans[4]]] and overlay.open_button.isEnabled()
