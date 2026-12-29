"""Tests for app.lamp_panel — mfg_date wiring, registry, public API."""

from pathlib import Path
from typing import List, Tuple

import pytest

from PySide6.QtCore import QDate

from app.lamp_panel import LampPanel, lamp_by_now
from lm19.config import find_lamp, load_lamps
from tests._main_window import main_window


@pytest.fixture
def panel(qtbot):
    p = LampPanel()
    qtbot.addWidget(p)
    return p


class TestTheId:
    """The field began with "L1", and every first tube of an evening went into
    the history of the lamp that is called so."""

    def test_nobody_has_given_it_one_yet(self, panel):
        assert (panel.lamp_id_edit.text(), panel.typed_id()) == ("", "")
        assert panel.lamp_id() == "L1"          # what it is filed under, if the user says so
        panel.lamp_id_edit.setText(" B7 ")
        assert (panel.typed_id(), panel.lamp_id()) == ("B7", "B7")

    def test_nor_has_the_program_at_its_start(self, qapp):
        """... on any of its tabs, for a scan, a test or a point by hand."""
        with main_window(lamp_id="") as window:
            assert [panel.typed_id() for panel in (window.lamp_panel, window.health_tab.lamp_panel)] == ["", ""]
            assert window.manual_tab.get_lamp_id() == ""

    @pytest.mark.parametrize("measured_on, whose", [
        (("EL84", "A1"), ("EL84", "A1")), (("ECC83", "A1"), ("ECC83", "A1")),
        (("EL84", ""), ("EL84", "B7")),         # named since
        (("ECC83", ""), ("ECC83", "L1"))])      # another tube has been chosen since: nobody will name it
    def test_a_lamp_is_named_after_it_was_measured(self, measured_on, whose):
        assert lamp_by_now(measured_on, ("EL84", "B7")) == whose


class TestMfgDateWidget:
    def test_default_disabled_returns_empty(self, panel):
        # Checkbox unchecked by default, edit disabled
        assert not panel.mfg_date_cb.isChecked()
        assert not panel.mfg_date_edit.isEnabled()
        assert panel.mfg_date() == ""

    def test_enable_returns_yyyy_mm(self, panel):
        panel.mfg_date_cb.setChecked(True)
        panel.mfg_date_edit.setDate(QDate(1972, 5, 1))
        assert panel.mfg_date() == "1972-05"
        assert panel.mfg_date_edit.isEnabled()

    def test_disable_returns_empty_even_with_valid_date(self, panel):
        panel.mfg_date_cb.setChecked(True)
        panel.mfg_date_edit.setDate(QDate(1972, 5, 1))
        panel.mfg_date_cb.setChecked(False)
        assert panel.mfg_date() == ""

    def test_set_mfg_date_from_string(self, panel):
        panel.set_mfg_date("1965-11")
        assert panel.mfg_date_cb.isChecked()
        assert panel.mfg_date_edit.isEnabled()
        assert panel.mfg_date() == "1965-11"

    def test_set_mfg_date_empty_clears(self, panel):
        panel.set_mfg_date("1965-11")
        panel.set_mfg_date("")
        assert not panel.mfg_date_cb.isChecked()
        assert panel.mfg_date() == ""

    def test_set_mfg_date_invalid_string_noop(self, panel):
        panel.set_mfg_date("not-a-date")
        assert panel.mfg_date() == ""

    def test_min_date_clamps_to_1900(self, panel):
        panel.mfg_date_cb.setChecked(True)
        panel.mfg_date_edit.setDate(QDate(1500, 1, 1))
        # Qt clamps to minimumDate
        assert panel.mfg_date_edit.date().year() >= 1900

    def test_max_date_is_today_or_earlier(self, panel):
        panel.mfg_date_cb.setChecked(True)
        # Try to set a future date — Qt clamps to maximumDate (today)
        future = QDate.currentDate().addYears(10)
        panel.mfg_date_edit.setDate(future)
        assert panel.mfg_date_edit.date() <= QDate.currentDate()


class TestMfgDateRegistry:
    def test_remembers_per_lamp_id(self, panel):
        panel.lamp_id_edit.setText("L1")
        panel.set_mfg_date("1972-05")
        # Switch to an unknown lamp — the date must clear (not carry over).
        panel.lamp_id_edit.setText("L2")
        assert panel.mfg_date() == ""
        # Switch back to L1 — registry should propose its previous value.
        panel.lamp_id_edit.setText("L1")
        assert panel.mfg_date() == "1972-05"

    def test_empty_id_does_not_pollute_default_registry(self, panel):
        """A date entered while the id field is empty must NOT be stashed under
        DEFAULT_LAMP_ID — write/read consistency with the fallback-free lookup."""
        panel.lamp_id_edit.setText("")     # clear the default 'L1'
        panel.set_mfg_date("1970-01")       # date entered with an empty id
        assert panel._mfg_registry.get("L1") != "1970-01"

    def test_disable_does_not_clear_registry(self, panel):
        panel.lamp_id_edit.setText("L1")
        panel.set_mfg_date("1972-05")
        panel.mfg_date_cb.setChecked(False)
        # New scan would save without mfg_date for this measurement —
        # but registry still has it for next time.
        panel.lamp_id_edit.setText("L2")
        panel.set_mfg_date("")
        panel.lamp_id_edit.setText("L1")
        assert panel.mfg_date() == "1972-05"

    def test_unknown_id_clears_stale_carryover(self, panel):
        """A date auto-filled while the id was 'L1' must NOT carry over when the
        id changes to an unknown 'L10' (write mfg only when explicitly entered)."""
        panel.lamp_id_edit.setText("L1")
        panel.set_mfg_date("1965-03")
        panel.lamp_id_edit.setText("L9")       # leave it, so that L1 is a change
        panel.lamp_id_edit.setText("L1")
        assert panel.mfg_date() == "1965-03"   # auto-filled from registry
        panel.lamp_id_edit.setText("L10")      # unknown id
        # Unfixed: no else-branch → the L1 date stays checked under L10.
        assert panel.mfg_date() == ""

    def test_clearing_id_does_not_autofill_default(self, panel):
        """Clearing the id field must not auto-fill the DEFAULT lamp's date
        (the old `text or DEFAULT_LAMP_ID` resolved '' to L1)."""
        panel.lamp_id_edit.setText("L1")
        panel.set_mfg_date("1965-03")
        panel.lamp_id_edit.setText("")
        assert panel.mfg_date() == ""

    def test_empty_id_is_remembered_under_no_lamp(self, panel):
        panel.lamp_id_edit.setText("")
        panel.set_mfg_date("1970-01")
        panel.lamp_id_edit.setText("L1")
        assert panel.mfg_date() == ""
        panel.lamp_id_edit.setText("")
        assert panel.mfg_date() == ""


class TestTheDateIsOfTheTypeAndTheId:
    """Every type has its "L1": the date of an EL84 of that ID went into the
    record of the ECC83 of the same."""

    FIRST, SECOND = "EL84", "ECC83"

    @pytest.fixture
    def lamps(self, panel):
        lamps = [lamp for lamp in load_lamps() if lamp.tube_type in (self.FIRST, self.SECOND)]
        panel.set_lamps(lamps, self.FIRST)
        panel.tube_combo.currentTextChanged.connect(
            lambda tube: panel.apply_lamp(find_lamp(lamps, tube)))
        panel.apply_lamp(find_lamp(lamps, self.FIRST))
        panel.lamp_id_edit.setText("L1")
        panel.set_mfg_date("1972-05")
        return lamps

    def test_another_type_has_none_under_the_same_id(self, panel, lamps):
        panel.tube_combo.setCurrentText(self.SECOND)
        assert panel.mfg_date() == ""
        for lamp_id in ("L2", "L1"):                # typed anew it was filled in, too
            panel.lamp_id_edit.setText(lamp_id)
            assert panel.mfg_date() == "", lamp_id

    def test_each_type_comes_back_to_its_own(self, panel, lamps):
        panel.tube_combo.setCurrentText(self.SECOND)
        panel.set_mfg_date("1961-11")
        for tube, date in ((self.FIRST, "1972-05"), (self.SECOND, "1961-11"), (self.FIRST, "1972-05")):
            panel.tube_combo.setCurrentText(tube)
            assert panel.mfg_date() == date, tube

    def test_a_card_read_anew_leaves_the_date_that_stands(self, panel, lamps):
        """... or none: the user has taken it off for this measurement."""
        card = find_lamp(lamps, self.FIRST)
        panel.apply_lamp(card)
        assert panel.mfg_date() == "1972-05"
        panel.mfg_date_cb.setChecked(False)
        panel.apply_lamp(card)
        assert panel.mfg_date() == ""


class TestTheTubeChosenStaysChosen:
    """Reading the cards anew put the first tube of the list in the place of
    the one that stood there."""

    @pytest.fixture
    def put(self, panel):
        """Puts these tubes into the list, as a reading of the cards does;
        what is gone from it, and what stands chosen."""
        every = {lamp.tube_type: lamp for lamp in load_lamps()}

        def put(*tubes: str, chosen: str = "") -> Tuple[str, str]:
            gone = panel.set_lamps([every[tube] for tube in tubes],
                                   chosen or panel.tube_combo.currentText())
            return gone, panel.tube_combo.currentText()
        return put

    def test_where_the_list_has_it(self, put):
        assert put("6AC7", "EL84", "KT88", chosen="KT88") == ("", "KT88")
        assert put("KT88", "EL84") == ("", "KT88")

    def test_one_whose_card_is_gone_comes_back_with_it(self, put):
        put("6AC7", "EL84", "KT88", chosen="KT88")
        assert put("6AC7", "EL84") == ("KT88", "6AC7")
        assert put("EL84", "6AC7") == ("", "6AC7")          # still without it: that has been said
        assert put("6AC7", "EL84", "KT88") == ("", "KT88")
        assert put("KT88", "EL84") == ("", "KT88")

    def test_unless_another_has_been_chosen_meanwhile(self, panel, put):
        put("6AC7", "EL84", "KT88", chosen="KT88")
        put("6AC7", "EL84")
        panel.tube_combo.setCurrentText("EL84")
        assert put("6AC7", "EL84", "KT88") == ("", "EL84")

    def test_a_list_without_any_and_back(self, put):
        put("6AC7", "KT88", chosen="KT88")
        assert put() == ("KT88", "")
        assert put("6AC7", "KT88") == ("", "KT88")

    def test_the_first_list_of_all(self, put):
        assert put("6AC7", "EL84") == ("", "6AC7")

    def test_nothing_is_said_of_a_tube_that_stays(self, panel, put):
        """The signal of the list fills the page from the card."""
        put("6AC7", "EL84", "KT88", chosen="EL84")
        heard: List[str] = []
        panel.tube_changed.connect(heard.append)
        put("KT88", "EL84", "6AC7")
        assert heard == []

    def test_the_window_for_the_list_has_the_cards_of_the_list(self, panel, put, monkeypatch):
        """Opened between an edit of the file and "Reload", it offered tubes
        the list did not have yet."""
        put("6AC7", "KT88")
        monkeypatch.setattr("lm19.config.lamps_file", lambda: Path("nowhere") / "lamps.json")
        data = panel.tube_combo._loader()
        assert [record.key for record in data.records if record.lamp is not None] == ["6AC7", "KT88"]


def _card(anodes: int, anode_default):
    from lm19.config import LampConfig, LampRange
    from lm19.constants import TOPOLOGY_PENTODE
    span = LampRange(0.0, 1.0, 1.0)
    return LampConfig(tube_type="ECL82P", socket="J", anodes=anodes, warmup_s=0,
                      topology=TOPOLOGY_PENTODE, uh=6.3, ih=0.78, ug1=-16.0, ua=200.0,
                      ia=35.0, ug2=200.0, ig2=7.0, s=6.4, r=16.0, k=9.5,
                      ranges={"ua": span, "ug1": span, "ug2": span}, limits={},
                      anode_default=anode_default)


class TestTheAnodeACardMeasuresWith:
    """The panel, the wiring table of the reference and the socket check
    all take the card's anode from LampConfig.measuring_anode."""

    @pytest.mark.parametrize("anodes, anode_default, expected", [
        (1, None, 1), (1, 2, 1), (2, None, 1), (2, 1, 1), (2, 2, 2)])
    def test_the_card_names_anode_2_only_with_two_anodes(self, anodes, anode_default, expected):
        assert _card(anodes, anode_default).measuring_anode == expected

    @pytest.mark.parametrize("anode_default", [None, 1, 2])
    def test_the_panel_selects_the_anode_the_card_measures_with(self, panel, anode_default):
        card = _card(2, anode_default)
        panel.apply_lamp(card)
        chosen = panel.anode_2 if card.measuring_anode == 2 else panel.anode_1
        assert chosen.isChecked() and panel.anode_2.isEnabled()
        assert panel.anode_2.isChecked() == (anode_default == 2)


def test_the_date_of_a_lamp_is_said_while_it_is_ticked(panel):
    """... as YYYY-MM -- the month the field stands at: this one, until another
    is chosen."""
    this_month = QDate.currentDate().toString("yyyy-MM")
    for ticked in (False, True, False):
        panel.mfg_date_cb.setChecked(ticked)
        assert panel.mfg_date() == (this_month if ticked else "")
