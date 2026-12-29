"""The card of one tube: header, modes, pinout and wiring, analogs, models,
the user's measurements and the local datasheets.

The world is ``tests/_tube_fixtures.py``. Expected texts are built from
the locale strings and the fixture numbers, not from the card's code.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import List

import pyqtgraph as pg
import pytest
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication

import app.tube_card_builder as tcb
from app.tube_browser import load_reference_data
from app.tube_card_text import DOT_JOINER
from app.tube_card_builder import (
    PAGES,
    TubeCard,
    sheet_mode_text,
)
from app.ui_theme import (
    COLOR_BADGE_BAD_BG,
    COLOR_BADGE_MINE_BG,
    COLOR_BADGE_OK_BG,
    COLOR_BADGE_SIM_BG,
    COLOR_WARN_BG,
)
from i18n_setup import t
from lm19.constants import TOPOLOGY_TRIODE
from lm19.tube_bases import BASE_NOVAL, BASE_OCTAL, KNOWN_BASES
from lm19.tube_catalog import (
    ELECTRODE_ANODE,
    ELECTRODE_FREE,
    ELECTRODE_GRID2,
    ELECTRODE_INTERNAL,
    FIT_PROBLEMS,
    KIND_DUAL_BEAM_TETRODE,
    KINDS,
    LINK_RELATIONS,
    MODE_CIRCUIT_PUSH_PULL,
    MODE_CIRCUITS,
    MODE_CLASS_AB1,
    MODE_CONNECTION_ULTRALINEAR,
    NAME_RELATIONS,
    ORIGINS,
    SECTION_FIRST,
    SECTION_SECOND,
    SIGNAL_A1,
    SIGNAL_A2,
    PinElectrode,
)
from lm19.tube_catalog import parse_catalogue
from lm19.tube_reference import (
    BEYOND_REASONS,
    CARD_NOTES,
    MODE_ROW_SHEET,
    PINOUT_VERDICTS,
    BeyondTester,
    ModeRow,
    build_records,
)
from tests._tube_fixtures import COUNTS, catalogue_dict, lamp, sec, world_data, world_lamps
from tests._ui_probe import tooltip_complaints

pytestmark = pytest.mark.usefixtures("qapp")


MINUS = chr(0x2212)
LOCALES = Path(__file__).resolve().parent.parent / "locales"
# each map from a code to its label, beside the registry of the codes
LABEL_MAPS = {"bases": (tcb.BASE_KEYS, KNOWN_BASES), "kinds": (tcb.KIND_KEYS, KINDS),
              "origins": (tcb.ORIGIN_KEYS, ORIGINS),
              "relations": (tcb.RELATION_KEYS, NAME_RELATIONS | LINK_RELATIONS),
              "circuits": (tcb.CIRCUIT_KEYS, MODE_CIRCUITS),
              "verdicts": (tcb.VERDICT_KEYS, PINOUT_VERDICTS),
              "socket_fit": (tcb.FIT_PROBLEM_KEYS, FIT_PROBLEMS),
              "beyond_tester": (tcb.BEYOND_KEYS, BEYOND_REASONS),
              "card_notes": (tcb.CARD_NOTE_KEYS, CARD_NOTES)}


@pytest.fixture()
def world(tmp_path):
    return world_data(tmp_path)


def _card(world, key: str) -> TubeCard:
    card = TubeCard(world.records, world.panel, world.limits, world.datasheets)
    card.set_record(next(r for r in world.records if r.key == key))
    return card


def _texts(table) -> list:
    return [[table.item(i, j).text() if table.item(i, j) else ""
             for j in range(table.columnCount())] for i in range(table.rowCount())]


@pytest.fixture()
def own_stores():
    """The stores the rows count records in, of the test's own: what the
    user keeps on the disk counts nothing here."""


class TestHeader:
    def test_the_title_names_and_line(self, world):
        card = _card(world, "EL84")
        assert card.w.title.text() == "EL84"
        assert "6BQ5" in card.w.names.text() and "N709" in card.w.names.text()
        assert card.w.line.text() == t(
            "tubes.card_line", kind=t("tubes.kind_full_pentode"), base=t("tubes.base_noval"),
            heater=t("tubes.heater_volts_amps", uh="6.3", ih="0.76"))

    def test_badges_of_a_tube_on_a_panel_socket_with_my_records(self, world):
        badges = _card(world, "EL84").badges(next(r for r in world.records if r.key == "EL84"))
        texts = [text for text, _, _ in badges]
        assert t("tubes.badge_socket", socket="B") in texts
        assert t("tubes.badge_tester_can") in texts        # a tester entry by its card
        assert t("tubes.badge_mine", scans=34, health=71) in texts
        assert any(bg == COLOR_BADGE_MINE_BG for _, bg, _ in badges)

    def test_a_borrowed_model_says_whose(self, world):
        record = next(r for r in world.records if r.key == "6P18X")
        texts = [text for text, _, _ in _card(world, "6P18X").badges(record)]
        assert any(t("tubes.badge_borrowed", tube="EL84") in text for text in texts)

    @pytest.mark.parametrize("key, colour", [("SMALLDHT", COLOR_BADGE_OK_BG),
                                             ("BIGDHT", COLOR_BADGE_BAD_BG)])
    def test_a_tube_for_calculation_only_says_whether_the_tester_can(self, world, key, colour):
        record = next(r for r in world.records if r.key == key)
        badges = _card(world, key).badges(record)
        assert badges[0][1] == COLOR_BADGE_SIM_BG
        assert badges[1][1] == colour

    def test_the_external_connector_badge(self, world):
        record = next(r for r in world.records if r.key == "6SC7")
        texts = [text for text, _, _ in _card(world, "6SC7").badges(record)]
        assert t("tubes.badge_external", letter="J") in texts

    def test_no_record_empties_the_card(self, world):
        card = _card(world, "EL84")
        card.set_record(None)
        assert card.record() is None and card.w.title.text() == t("tubes.no_selection")
        assert card.w.badges.count() == 0


class TestModes:
    def test_the_card_row_first_then_the_datasheet_modes(self, world):
        card = _card(world, "EL84")
        rows = _texts(card.w.modes_table)
        assert [r[0] for r in rows] == [
            t("tubes.mode_tester"), t("tubes.mode_tester_triode"),
            ", ".join([t("tubes.mode_class", cls="A"), t("tubes.circuit_single")]),
            ", ".join([t("tubes.mode_class", cls="A"), t("tubes.circuit_single"),
                       t("tubes.connection_triode")])]

    def test_an_ultra_linear_mode_names_its_tap(self):
        row = ModeRow(MODE_ROW_SHEET, MODE_CLASS_AB1, MODE_CIRCUIT_PUSH_PULL,
                      MODE_CONNECTION_ULTRALINEAR, {"ua": 390.0, "tap": 43.0},
                      frozenset(), None, "")
        assert TubeCard.mode_label(row) == ", ".join([
            t("tubes.mode_class", cls=MODE_CLASS_AB1), t("tubes.circuit_push_pull"),
            t("tubes.connection_ultralinear_tap", tap="43")])
        # the comparison groups the modes of several taps under one title
        assert sheet_mode_text(MODE_CLASS_AB1, MODE_CIRCUIT_PUSH_PULL,
                               MODE_CONNECTION_ULTRALINEAR).endswith(
            t("tubes.connection_ultralinear"))

    def test_values_the_card_states_otherwise_are_highlighted(self, world):
        card = _card(world, "EL84")
        table = card.w.modes_table
        titles = [table.horizontalHeaderItem(j).text() for j in range(table.columnCount())]
        s_col, ri_col, mu_col = (titles.index(t("tubes.col_s")), titles.index(t("tubes.col_ri")),
                                 titles.index(t("tubes.col_mu")))
        warn = QColor(COLOR_WARN_BG)
        assert table.item(0, s_col).background().color() == warn      # 11 vs 11.3
        assert table.item(0, ri_col).background().color() == warn     # 40 vs 38
        assert table.item(0, mu_col).background().color() != warn     # 19 = 19

    def test_a_computed_value_is_marked_and_explained(self, world):
        card = _card(world, "EL84")
        rows = _texts(card.w.modes_table)
        titles = [card.w.modes_table.horizontalHeaderItem(j).text()
                  for j in range(card.w.modes_table.columnCount())]
        assert rows[3][titles.index(t("tubes.col_ug1"))] == MINUS + "9.2*"
        assert t("tubes.modes_note_computed", mark="*") in card.w.modes_note.text()

    def test_the_datasheet_note_of_a_mode_is_the_tooltip_of_its_row(self, world):
        data = catalogue_dict()
        data["tubes"]["EL84"]["modes"][0]["note"] = "ia and ig2 per tube"
        records = build_records(world_lamps(), parse_catalogue(data), dict(COUNTS))
        card = TubeCard(records, world.panel, world.limits, world.datasheets)
        card.set_record(next(r for r in records if r.key == "EL84"))
        table = card.w.modes_table
        # rows: the card, the card triode-connected, then the datasheet's two
        assert {table.item(2, j).toolTip() for j in range(table.columnCount())} == {
            "ia and ig2 per tube"}
        assert table.item(3, 0).toolTip() == "" and table.item(0, 0).toolTip() == ""
        assert t("tubes.modes_note_notes") in card.w.modes_note.text()

    def test_without_notes_no_word_of_them(self, world):
        assert t("tubes.modes_note_notes") not in _card(world, "EL84").w.modes_note.text()

    def test_the_load_is_shown_in_kiloohms(self, world):
        card = _card(world, "EL84")
        titles = [card.w.modes_table.horizontalHeaderItem(j).text()
                  for j in range(card.w.modes_table.columnCount())]
        assert _texts(card.w.modes_table)[2][titles.index(t("tubes.mcol_ra"))] == "5.2"

    def test_no_datasheet_mode_is_said(self, world):
        assert t("tubes.modes_none") in _card(world, "6P18X").w.modes_note.text()


class TestPinoutAndWiring:
    def test_the_drawing_gets_the_basing_and_the_side(self, world):
        card = _card(world, "EL84")
        assert card.w.pinout_view.layout_shown() is not None
        card.w.view_top.setChecked(True)
        assert card.w.pinout_view.is_from_above()
        card.w.view_bottom.setChecked(True)
        assert not card.w.pinout_view.is_from_above()

    def test_the_legend_names_the_electrodes_of_the_tube(self, world):
        legend = _card(world, "EL84").w.legend.text()
        assert t("pinout.electrode_g3") in legend and t("pinout.electrode_ic") in legend
        assert t("pinout.electrode_f") not in legend

    def test_the_heater_pins_follow_the_option_the_card_uses(self, world):
        line = _card(world, "ECC82").w.heater_line.text()
        assert line == t("tubes.heater_pins", heater=t("tubes.heater_volts_amps", uh="12.6",
                                                        ih="0.15"), pins="4" + chr(0x2013) + "5")

    def test_a_panel_socket_names_the_anode_and_heater_pins(self, world):
        card = _card(world, "EL84")
        text = card.w.connection_text.text()
        assert t("tubes.anode_to_pins", anode=1, pins="7") in text
        assert t("tubes.heater_to_pins", pins="4, 5") in text
        assert t("tubes.ic_note", pins="1, 6, 8") in text
        assert card.w.panel_map.highlight() == "B" and card.w.wiring_table.isHidden()
        assert t("tubes.verdict_fits", socket="B", problems="") in card.w.pinout_source.text()

    @pytest.mark.usefixtures("own_stores")
    def test_one_such_pin_is_one(self):
        """"Pins 1 are connected inside the tube"."""
        data = load_reference_data()
        alone = [r for r in data.records if r.basing is not None and r.socket in data.panel.sockets
                 and len(r.basing.pins_of(ELECTRODE_INTERNAL)) == 1]
        assert alone
        card = TubeCard(data.records, data.panel, data.limits, data.datasheets)
        pin = alone[0].basing.pins_of(ELECTRODE_INTERNAL)[0]
        html = card.connection_html(alone[0])
        assert t("tubes.ic_note_one", pins=str(pin)) in html
        assert t("tubes.ic_note", pins=str(pin)) not in html

    def test_the_external_connector_lists_every_terminal_in_order(self, world):
        card = _card(world, "6SC7")
        rows = _texts(card.w.wiring_table)
        assert [r[0] for r in rows] == list(world.panel.external_signals)
        assert not card.w.wiring_table.isHidden() and card.w.panel_map.highlight() == "J"
        assert t("tubes.series_note", resistors="").split(":")[0] in card.w.connection_text.text()

    def test_the_wiring_table_of_the_connector_stands_beside_the_panel(self, world):
        # the table is the instruction for wiring the tube's own socket: it
        # takes the height of the box beside the panel, not what is left under it
        card = _card(world, "6SC7")
        card.resize(1500, 700)
        card.w.tabs.setCurrentIndex(tcb.PAGE_PINOUT)
        card.show()
        QApplication.processEvents()
        table, panel_map = card.w.wiring_table, card.w.panel_map
        table_left = table.mapTo(card, table.rect().topLeft()).x()
        map_right = panel_map.mapTo(card, panel_map.rect().topRight()).x()
        assert table_left > map_right
        assert table.height() > panel_map.height()
        card.close()

    def test_a_resistance_is_written_with_the_unit_of_the_locale(self):
        assert tcb.ohms_text(10.0) == t("tubes.value_ohm", v="10")
        assert tcb.ohms_text(10000.0) == t("tubes.value_kohm", v="10")
        assert tcb.ohms_text(100.0) != tcb.ohms_text(100000.0)

    def test_an_anode_at_the_top_of_the_bulb_is_named_in_the_wiring(self, world):
        record = next(r for r in world.records if r.key == "6SC7")
        anodes = {p: els for p, els in record.basing.pins.items()
                  if any(e.code == ELECTRODE_ANODE for e in els)}
        capped = dataclasses.replace(
            record.basing,
            pins={**record.basing.pins, **{p: (PinElectrode(ELECTRODE_FREE),) for p in anodes}},
            top_caps=tuple(anodes[p] for p in sorted(anodes)))
        card = TubeCard(world.records, world.panel, world.limits, world.datasheets)
        card.set_record(dataclasses.replace(record, basing=capped))
        rows = {r[0]: r[1] for r in _texts(card.w.wiring_table)}
        assert rows[SIGNAL_A1] == t("tubes.top_lead") and rows[SIGNAL_A2] == t("tubes.top_lead")

    def test_a_tube_for_calculation_only_says_so(self, world):
        card = _card(world, "BIGDHT")
        assert card.w.connection_text.text() == t("tubes.reference_only_note")
        assert card.w.panel_map.highlight() is None


class TestATubeOfTwoSystems:
    """Two tetrodes in one bulb, the anodes at the top, one screen grid
    between them (as the 829B), with a card that measures them together
    and one that measures them in turn."""

    PAIR, HALF = "TWIN", "TWIN_half"

    @pytest.fixture()
    def twin(self, world):
        data = catalogue_dict()
        pins = data["basings"]["8SX"]["pins"]
        pins["1"] = [ELECTRODE_GRID2]
        pins["2"] = pins["5"] = [ELECTRODE_FREE]
        data["basings"]["8SX"]["top_caps"] = [[sec(ELECTRODE_ANODE, SECTION_FIRST)],
                                              [sec(ELECTRODE_ANODE, SECTION_SECOND)]]
        data["tubes"]["6SC7X"].update(kind=KIND_DUAL_BEAM_TETRODE, model=None,
                                      tester={self.PAIR: None, self.HALF: None},
                                      still_air={"pa": 30, "source": {
                                          "url": "https://example.org/829B.pdf",
                                          "page": 2, "doc": "Maker 829B (1963)"}})
        lamps = [lamp(self.PAIR, socket="J", anodes=1, ia=120.0, pa=40.0),
                 lamp(self.HALF, socket="J", anodes=2, ia=60.0, pa=20.0)]
        for card, pg2, ia in zip(lamps, (7.0, 3.5), (166.0, 83.0)):
            card.pig2_max, card.ia_max_limit = pg2, ia
        records = build_records(lamps, parse_catalogue(data))

        def shown(key: str) -> TubeCard:
            card = TubeCard(records, world.panel, world.limits, world.datasheets)
            card.set_record(next(r for r in records if r.key == key))
            return card
        return shown

    @staticmethod
    def _leads(card: TubeCard) -> dict:
        return {row[0]: row[1] for row in _texts(card.w.wiring_table)}

    def test_measured_together_both_top_leads_go_to_the_first_anode(self, twin):
        leads = self._leads(twin(self.PAIR))
        assert leads[SIGNAL_A1] == t("tubes.top_leads_both")
        assert leads[SIGNAL_A2] == t("tubes.no_value")

    def test_measured_in_turn_each_anode_has_a_lead(self, twin):
        leads = self._leads(twin(self.HALF))
        assert leads[SIGNAL_A1] == leads[SIGNAL_A2] == t("tubes.top_lead")

    def test_the_card_of_the_pair_says_its_values_are_the_pairs(self, twin):
        card, words = twin(self.PAIR), t("tubes.note_both_sections")
        assert words in card.w.modes_note.text()
        assert words in card.w.wiring_note.text() and not card.w.wiring_note.isHidden()

    def test_the_card_of_one_warns_of_the_screen_before_the_wiring(self, twin):
        card, words = twin(self.HALF), t("tubes.note_common_screen")
        assert words in card.w.wiring_note.text() and not card.w.wiring_note.isHidden()
        assert t("tubes.external_note", letter="J") in card.w.connection_text.text()
        box = card.w.wiring_note.parentWidget().layout()
        assert box.indexOf(card.w.wiring_note) == 0
        # it tells how to wire the tube, not what the values are
        assert words not in card.w.modes_note.text()
        assert t("tubes.note_both_sections") not in card.w.modes_note.text()

    @pytest.mark.parametrize("key, scope, values", [
        (PAIR, "tubes.both_sections", ("40", "7", "166")),
        (HALF, "tubes.per_section", ("20", "3.5", "83"))])
    def test_every_limit_says_of_what_it_is(self, twin, key, scope, values):
        pa, pg2, ia = values
        html = twin(key).w.limits_label.text()
        for label, text in ((t("tubes.limit_pa"), t("tubes.value_w", v=pa)),
                            (t("tubes.limit_pg2"), t("tubes.value_w", v=pg2)),
                            (t("tubes.limit_ia"), t("tubes.value_ma", v=ia))):
            assert f"{label}: <b>{text} {t(scope)}</b>" in html

    def test_a_tube_on_a_panel_socket_is_told_the_same_way(self, world):
        # the note belongs to the tube, not to the external connector
        data = catalogue_dict()
        data["basings"]["9AX"]["pins"]["9"] = [ELECTRODE_GRID2]
        data["tubes"]["12AU7"]["heater"] = [{"uh": 12.6, "ih": 0.15, "between": [[4], [5]]}]
        records = build_records([lamp("ECC82", socket="G", anodes=2, uh=12.6)],
                                parse_catalogue(data))
        card = TubeCard(records, world.panel, world.limits, world.datasheets)
        card.set_record(next(r for r in records if r.key == "ECC82"))
        assert card.w.wiring_table.isHidden()
        assert t("tubes.note_common_screen") in card.w.wiring_note.text()
        assert t("tubes.anode_to_pins", anode=1, pins="1") in card.w.connection_text.text()

    def test_other_tubes_have_no_such_words(self, world):
        for key in ("EL84", "ECC82", "6SC7", "BIGDHT"):
            card = _card(world, key)
            assert card.w.wiring_note.isHidden() and card.w.wiring_note.text() == "", key
            assert t("tubes.note_both_sections") not in card.w.modes_note.text(), key

    def test_the_note_goes_with_its_tube(self, twin, world):
        card = twin(self.HALF)
        card.set_record(next(r for r in world.records if r.key == "EL84"))
        assert card.w.wiring_note.isHidden() and card.w.wiring_note.text() == ""
        card = twin(self.HALF)
        card.set_record(None)
        assert card.w.wiring_note.isHidden()

    @pytest.mark.parametrize("locale", sorted(p.stem for p in LOCALES.glob("*.json")))
    @pytest.mark.parametrize("key", [PAIR, HALF])
    def test_the_words_of_the_wiring_box_are_shown_whole(self, twin, locale, key):
        # the size the card has in the picker on a laptop screen; the words
        # under the panel were cut when the note stood in the same column
        from i18n_setup import locale_override
        with locale_override(locale):
            card = twin(key)
            card.resize(1298, 415)
            card.w.tabs.setCurrentIndex(tcb.PAGE_PINOUT)
            card.show()
            QApplication.processEvents()
            for label in (card.w.wiring_note, card.w.connection_text):
                assert label.text()
                assert label.height() >= label.heightForWidth(label.width()), label.text()
            card.close()

    def test_a_capacitance_no_sheet_prints_is_a_dash(self, world, monkeypatch):
        """The sheet of the PCL86 prints none of the anode to the rest: a
        zero there would say that the tube has no such capacitance."""
        import dataclasses
        ref = tcb.lookup_tube("PCL86_pentode")
        assert ref.caps.ccp == 0.0
        monkeypatch.setattr(tcb, "lookup_tube", lambda _name: ref)
        without = _card(world, "EL84").w.limits_label.text()
        monkeypatch.setattr(tcb, "lookup_tube", lambda _name: dataclasses.replace(
            ref, caps=dataclasses.replace(ref.caps, ccp=6.5)))
        printed = _card(world, "EL84").w.limits_label.text()
        row = {"cin": tcb.number_text(ref.caps.ccg1), "cag": tcb.number_text(ref.caps.cpg1)}
        assert t("tubes.caps_pentode", cout=t("tubes.no_value"), **row) in without
        assert t("tubes.caps_pentode", cout="6.5", **row) in printed

    def test_capacitances_of_another_tube_are_called_so(self, world):
        """6P18X of the fixture is drawn with the set of EL84."""
        borrowed = next(r for r in world.records if r.model_borrowed_from)
        html = _card(world, borrowed.key).w.limits_label.text()
        whose = t("tubes.badge_borrowed", tube=borrowed.model_borrowed_from)
        assert f"{t('tubes.caps_head')} ({whose})" in html
        own = _card(world, "EL84").w.limits_label.text()
        assert f"<b>{t('tubes.caps_head')}</b>" in own

    @pytest.mark.parametrize("key, pa", [(PAIR, "30"), (HALF, "15")])
    def test_a_limit_of_forced_air_tells_the_one_without_it(self, twin, key, pa):
        """The whole tube stands 30 W in still air, one half of it 15."""
        assert (t("tubes.limit_still_air", pa=t("tubes.value_w", v=pa))
                in twin(key).w.limits_label.text())

    def test_a_tube_that_needs_no_fan_says_nothing_of_it(self, world):
        record = next(r for r in world.records if r.key == "EL84")
        assert tcb.still_air_text(record) == ""

    def test_a_tube_of_one_system_gives_its_limits_without_a_scope(self, world):
        html = _card(world, "EL84").w.limits_label.text()
        assert t("tubes.limit_pa") in html
        assert t("tubes.per_section") not in html and t("tubes.both_sections") not in html

    def test_a_card_of_one_named_system_gives_limits_per_section(self, world):
        # ECC832_1: one anode, the pinout says the tube has two systems
        data = catalogue_dict()
        data["tubes"]["12AU7"]["tester"] = {"ECC82": SECTION_FIRST}
        records = build_records([lamp("ECC82", socket="G", topology=TOPOLOGY_TRIODE,
                                      anodes=1, uh=12.6)], parse_catalogue(data))
        card = TubeCard(records, world.panel, world.limits, world.datasheets)
        card.set_record(next(r for r in records if r.key == "ECC82"))
        assert t("tubes.per_section") in card.w.limits_label.text()


class TestAnalogs:
    def test_names_related_tubes_and_neighbours(self, world):
        card = _card(world, "EL84")
        rows = _texts(card.w.analogs_table)
        assert rows[0][0] == "EL84" and rows[0][1] == t("tubes.rel_selected")
        names = [r[0] for r in rows]
        assert {"6BQ5", "N709", "6BQ5A", "6P18X"} <= set(names)
        assert rows[names.index("6P18X")][1] == t("tubes.rel_pin_compatible")
        assert rows[names.index("6BQ5")][1] == (t("tubes.rel_equivalent") + " ("
                                                + t("tubes.origin_us") + ")")

    def test_another_name_of_the_same_tube_shows_equal_signs_not_numbers(self, world):
        card = _card(world, "EL84")
        table = card.w.analogs_table
        rows = _texts(table)
        titles = [table.horizontalHeaderItem(j).text() for j in range(table.columnCount())]
        other_name = rows[[r[0] for r in rows].index("6BQ5")]
        values = other_name[titles.index(t("tubes.col_ua")):titles.index(t("tubes.acol_mine"))]
        assert values and all(cell == "=" for cell in values)
        assert other_name[titles.index(t("tubes.acol_mine"))] == ""
        assert rows[0][titles.index(t("tubes.acol_mine"))] == "34 / 71"

    def test_a_link_entered_on_the_other_tube_is_shown_too(self, world):
        # the catalogue enters a link on one side: 6P18X names EL84 only
        data = catalogue_dict()
        del data["tubes"]["EL84"]["related"]
        records = build_records(world_lamps(), parse_catalogue(data), dict(COUNTS))
        card = TubeCard(records, world.panel, world.limits, world.datasheets)
        card.set_record(next(r for r in records if r.key == "EL84"))
        rows = _texts(card.w.analogs_table)
        names = [r[0] for r in rows]
        assert rows[names.index("6P18X")][1] == t("tubes.rel_pin_compatible")

    def test_a_related_tubes_differing_values_are_highlighted(self, world):
        card = _card(world, "EL84")
        table = card.w.analogs_table
        names = [r[0] for r in _texts(table)]
        row = names.index("6P18X")
        titles = [table.horizontalHeaderItem(j).text() for j in range(table.columnCount())]
        ua = titles.index(t("tubes.col_ua"))
        assert table.item(row, ua).background().color() == QColor(COLOR_WARN_BG)


class TestModels:
    def test_the_parameters_and_curves_of_the_reference_model(self, world):
        card = _card(world, "EL84")
        table = card.w.model_table
        names = [table.item(i, 0).text() for i in range(table.rowCount())]
        # parameters in the notation of the papers: mu as the Greek letter
        assert chr(0x3BC) in names and "kg1" in names and "mu" not in names
        curves = [i for i in card.w.model_plot.getPlotItem().listDataItems()
                  if isinstance(i, pg.PlotDataItem)]
        # Koren and Reefman, five levels each, the Pa max hyperbola and the point
        assert len(curves) == 2 * 5 + 2
        # ... the hyperbola to the end of the curves
        assert {round(float(curve.xData[-1]), 3) for curve in curves if len(curve.xData) > 1} == {
            round(float(curves[0].xData[-1]), 3)}
        assert t("tubes.models_levels", ug2="250", high=MINUS + "2.5",
                 low=MINUS + "12.5") in card.w.model_note.text()

    @pytest.mark.usefixtures("own_stores")
    def test_a_triode_has_no_screen_voltage(self):
        """"Ug2 = 0 V" stood under the curves of an ECC83."""
        data = load_reference_data()
        card = TubeCard(data.records, data.panel, data.limits, data.datasheets)
        for record in data.records:
            if record.lamp is None or record.model is None:
                continue
            card.set_record(record)
            assert ("Ug2" in card.w.model_note.text()) != record.lamp.is_triode, record.key

    def test_no_model_is_said(self, world):
        card = _card(world, "BIGDHT")
        assert card.w.model_table.rowCount() == 0
        assert card.w.model_note.text() == t("tubes.models_none")

    @staticmethod
    def _point_names(card) -> List[str]:
        return [i.name() for i in card.w.model_plot.getPlotItem().listDataItems()
                if isinstance(i, pg.PlotDataItem) and i.opts.get("symbol")]

    def test_the_point_says_whose_mode_it_is(self, world):
        # EL84 by its tester card; SMALLDHT, for calculation only, by its datasheet
        assert self._point_names(_card(world, "EL84")) == [t("tubes.plot_tester")]
        sheet = _card(world, "SMALLDHT")
        assert self._point_names(sheet) == [t("tubes.plot_sheet")]
        assert t("tubes.models_sheet_point") in sheet.w.model_note.text()
        assert t("tubes.models_sheet_point") not in _card(world, "EL84").w.model_note.text()

    def test_a_tube_whose_sheet_gives_no_mode_says_so_instead_of_an_empty_plot(self, world):
        data = catalogue_dict()
        data["tubes"]["SMALLDHT"]["modes"] = []
        records = build_records(world_lamps(), parse_catalogue(data), dict(COUNTS))
        card = TubeCard(records, world.panel, world.limits, world.datasheets)
        card.set_record(next(r for r in records if r.key == "SMALLDHT"))
        assert t("tubes.models_no_point") in card.w.model_note.text()
        assert card.w.model_plot.getPlotItem().listDataItems() == []

    def test_a_model_that_does_not_load_is_said(self, world, monkeypatch):
        monkeypatch.setattr(tcb, "load_reference_model", lambda key, model_type: None)
        card = _card(world, "EL84")
        assert t("tubes.models_failed", models="Koren" + DOT_JOINER + "Reefman") in \
            card.w.model_note.text()

    def test_the_plot_explains_itself(self, world):
        assert _card(world, "EL84").w.model_plot.toolTip() == t("tip.tubes_model_plot")


class TestMine:
    def test_the_scan_files_of_the_type_newest_first(self, world, stores):
        folder = stores / "measurements" / "EL84"
        folder.mkdir(parents=True)
        for name in ("L1__2026-04-02T11_59_43__first.json", "L2__2026-08-01T15_49_30__second.json"):
            (folder / name).write_text("{}", encoding="utf-8")
        rows = _texts(_card(world, "EL84").w.mine_table)
        assert rows == [["L2", "2026-08-01 15:49", "second"],
                        ["L1", "2026-04-02 11:59", "first"]]


class TestDatasheets:
    def test_every_local_copy_is_offered_and_opened(self, world, monkeypatch):
        for name in ("EL84_philips.pdf", "EL84_jj.pdf", "EL84X_other.pdf"):
            (world.datasheets / name).write_bytes(b"%PDF")
        opened = []
        monkeypatch.setattr(tcb.QDesktopServices, "openUrl",
                            lambda url: opened.append(url.toLocalFile()) or True)
        card = _card(world, "EL84")
        assert card.w.sheets_list.count() == 2 and card.w.sheets_button.isEnabled()
        assert len(card.w.sheets_button.menu().actions()) == 2
        card.w.sheets_open.click()
        first = Path(card.w.sheets_list.item(0).data(tcb.Qt.ItemDataRole.UserRole))
        assert Path(opened[-1]).name == first.name and first.name.startswith("EL84_")

    def test_a_copy_that_does_not_open_is_said(self, world, monkeypatch):
        (world.datasheets / "EL84_philips.pdf").write_bytes(b"%PDF")
        warned = []
        monkeypatch.setattr(tcb.QDesktopServices, "openUrl", lambda url: False)
        monkeypatch.setattr(tcb.QMessageBox, "warning",
                            lambda *args: warned.append(args[2]))
        card = _card(world, "EL84")
        assert card.open_datasheet(world.datasheets / "EL84_philips.pdf") is False
        assert warned and "EL84_philips.pdf" in warned[0]

    def test_no_copy_disables_the_button_and_says_so(self, world):
        card = _card(world, "ECC82")
        assert not card.w.sheets_button.isEnabled() and not card.w.sheets_open.isEnabled()
        assert card.w.sheets_note.text() == t("tubes.sheets_none")

    def test_a_folder_that_is_not_there_is_named(self, world, tmp_path):
        """A path mistyped in the configuration read as "no datasheets", at
        every tube; and a long one does not widen the card."""
        narrow = _card(world, "ECC82").w.sheets_note.minimumSizeHint().width()
        gone = tmp_path.joinpath(*["a_folder_of_a_long_path"] * 9)
        card = _card(dataclasses.replace(world, datasheets=gone), "ECC82")
        note = card.w.sheets_note
        assert note.text().replace(chr(0x200B), "") == t("tubes.sheets_no_folder", folder=str(gone))
        assert note.minimumSizeHint().width() < narrow + note.fontMetrics().horizontalAdvance("a" * 40)
        assert not card.w.sheets_button.isEnabled()


class TestEveryCodeHasALabel:
    """A code with no label shows as a dash (a base) or as the raw code;
    the codes come from the registries, not from a list kept here."""

    @pytest.mark.parametrize("name", sorted(LABEL_MAPS))
    def test_the_map_covers_its_registry(self, name):
        labels, registry = LABEL_MAPS[name]
        assert set(labels) == set(registry)

class TestReasonsAreWorded:
    """A reason the program finds is told in the user's language: every
    placeholder of its text is filled, and its numbers and pins show."""

    PROBLEM = dict(pins=(6,), found=(PinElectrode(ELECTRODE_ANODE, SECTION_SECOND),),
                   signal=SIGNAL_A2, expected=(1,), bases=(BASE_OCTAL, BASE_NOVAL))

    @pytest.mark.parametrize("locale", sorted(p.stem for p in LOCALES.glob("*.json")))
    def test_every_socket_problem_fills_its_text(self, locale):
        from i18n_setup import locale_override
        with locale_override(locale):
            for code in sorted(FIT_PROBLEMS):
                text = tcb.fit_problem_text(tcb.FitProblem(code, **self.PROBLEM), "G")
                assert text and "%{" not in text and "tubes." not in text, (locale, code)

    def test_the_numbers_and_pins_of_a_reason_show(self):
        text = tcb.fit_problem_text(tcb.FitProblem(tcb.FIT_ANODE_ELSEWHERE, **self.PROBLEM), "G")
        assert SIGNAL_A2 in text and "6" in text and "1" in text
        beyond = tcb.beyond_text(BeyondTester(tcb.BEYOND_PLATE_VOLTS, 1250.0, 300.0))
        assert beyond == t("tubes.beyond_plate_volts", value="1250", limit="300")

    def test_a_problem_on_one_pin_names_that_pin(self):
        from app.pinout_view import pin_label_text
        problem = tcb.FitProblem(tcb.FIT_WRONG_ELECTRODE, **self.PROBLEM)
        assert tcb.fit_problem_text(problem, "G") == t(
            "tubes.fit_wrong_electrode", pin="6", signal=SIGNAL_A2,
            electrodes=pin_label_text(self.PROBLEM["found"]))


class TestNoTube:
    def test_no_page_keeps_what_the_last_tube_showed(self, world):
        from PySide6.QtWidgets import QLabel, QListWidget, QTableWidget
        card = _card(world, "EL84")
        card.set_record(None)
        lasting = {"title", "analogs_note"}
        for f in dataclasses.fields(card.w):
            widget = getattr(card.w, f.name)
            if isinstance(widget, QTableWidget):
                assert widget.rowCount() == 0, f.name
            elif isinstance(widget, QListWidget):
                assert widget.count() == 0, f.name
            elif isinstance(widget, QLabel) and f.name not in lasting:
                assert widget.text() == "", f.name
        assert card.w.title.text() == t("tubes.no_selection")
        assert card.w.analogs_note.text() == t("tubes.analogs_legend")

    def test_an_empty_plot_shows_no_axes_of_the_last_tube(self, world):
        card = _card(world, "EL84")
        plot = card.w.model_plot.getPlotItem()
        assert plot.getAxis("bottom").isVisible() and plot.getAxis("left").isVisible()
        card.set_record(next(r for r in world.records if r.key == "BIGDHT"))
        assert not plot.getAxis("bottom").isVisible() and not plot.getAxis("left").isVisible()
        card.set_record(None)
        assert not plot.getAxis("bottom").isVisible()


def test_every_page_and_control_explains_itself(world):
    card = _card(world, "EL84")
    assert tooltip_complaints(card) == []
    for i, (title_key, tip_key) in enumerate(PAGES):
        assert card.w.tabs.tabText(i) == t(title_key)
        assert card.w.tabs.tabToolTip(i) == t(tip_key)
