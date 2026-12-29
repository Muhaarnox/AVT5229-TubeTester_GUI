"""The picker window that replaces the tube list, and the list that opens it.

The window is never run modally here: its ``exec`` is replaced by a stand-in
that selects a row and chooses (or cancels), so the path from the list to
the window and back is driven as the user drives it.
"""
from __future__ import annotations

from typing import List, Optional

import pytest
from PySide6.QtCore import QEvent, QRect, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QDialog

from app.lamp_panel import LampPanel
from app.tube_picker import TubePickerDialog, TubeSelectorCombo, dialog_size
from i18n_setup import t
from tests._tube_fixtures import world_data, world_lamps
from tests._ui_probe import tooltip_complaints

pytestmark = pytest.mark.usefixtures("qapp")


ITEMS = ("EL84", "ECC82", "6SC7")


@pytest.fixture()
def world(tmp_path):
    return world_data(tmp_path)


def _combo(world) -> TubeSelectorCombo:
    combo = TubeSelectorCombo(data_loader=lambda: world)
    for item in ITEMS:
        combo.addItem(item)
    return combo


def _drive(monkeypatch, *, choose: Optional[str], seen: List[TubePickerDialog]) -> None:
    """Stand in for the modal run: select *choose* and press Choose, or,
    when it is None, look at another tube and cancel."""
    def run(dialog: TubePickerDialog) -> int:
        seen.append(dialog)
        dialog.opened_at = dialog.browser.current_key()
        if choose is None:
            dialog.browser.select_key("6SC7")
            dialog.cancel_button.click()
        else:
            dialog.browser.select_key(choose)
            dialog.choose_button.click()
        return dialog.result()

    monkeypatch.setattr(TubePickerDialog, "exec", run)


class TestTheWindow:
    def test_it_opens_at_the_current_tube_and_names_it_on_the_button(self, world):
        dialog = TubePickerDialog(world, current="ECC82", choosable=ITEMS)
        assert dialog.browser.current_key() == "ECC82"
        assert dialog.choose_button.isEnabled()
        assert dialog.choose_button.text() == t("tubes.choose", tube="ECC82")

    def test_a_tube_the_list_lacks_cannot_be_chosen_and_says_why(self, world):
        dialog = TubePickerDialog(world, current="EL84", choosable=ITEMS)
        dialog.browser.select_key("BIGDHT")
        assert not dialog.choose_button.isEnabled() and dialog.value() is None
        assert dialog.why_label.text() == t("tubes.cannot_choose", tube="BIGDHT")
        dialog.choose()
        assert dialog.chosen() is None and dialog.result() != QDialog.DialogCode.Accepted

    def test_a_search_that_finds_nothing_leaves_nothing_to_choose(self, world):
        dialog = TubePickerDialog(world, current="ECC82", choosable=ITEMS)
        dialog.browser.set_search_text("no such tube")
        assert dialog.browser.shown_keys() == []
        assert not dialog.choose_button.isEnabled()
        assert dialog.choose_button.text() == t("tubes.choose_none")
        dialog.browser.set_search_text("el84")
        assert dialog.choose_button.isEnabled()
        assert dialog.choose_button.text() == t("tubes.choose", tube="EL84")

    def test_a_double_click_chooses(self, world):
        dialog = TubePickerDialog(world, current="EL84", choosable=ITEMS)
        row = dialog.browser.shown_keys().index("6SC7")
        dialog.browser.table.itemActivated.emit(dialog.browser.table.item(row, 0))
        assert dialog.result() == QDialog.DialogCode.Accepted and dialog.chosen() == "6SC7"

    def test_the_typed_text_and_the_restriction_reach_the_reference(self, world):
        dialog = TubePickerDialog(world, query="ecc", restriction=["ECC82", "EL84"])
        assert dialog.browser.search_text() == "ecc"
        assert dialog.browser.shown_keys() == ["ECC82"]

    def test_what_a_row_hands_back_is_the_hosts_choice(self, world):
        dialog = TubePickerDialog(world, current="ECC82", choosable=["12AU7"],
                                  value_of=lambda record: record.model)
        assert dialog.value() == "12AU7"

    def test_cancel_chooses_nothing(self, world):
        dialog = TubePickerDialog(world, current="EL84", choosable=ITEMS)
        rejected: List[bool] = []
        dialog.rejected.connect(lambda: rejected.append(True))
        dialog.browser.select_key("ECC82")
        dialog.cancel_button.click()
        assert rejected == [True] and dialog.chosen() is None

    def test_the_buttons_explain_themselves(self, world):
        dialog = TubePickerDialog(world, current="EL84", choosable=ITEMS)
        assert tooltip_complaints(dialog) == []
        assert dialog.isModal() and dialog.windowTitle() == t("tubes.picker_title")


class TestTheList:
    def test_the_list_opens_the_window_at_its_tube_offering_its_items(self, world, monkeypatch):
        seen: List[TubePickerDialog] = []
        _drive(monkeypatch, choose=None, seen=seen)
        combo = _combo(world)
        combo.setCurrentIndex(ITEMS.index("ECC82"))
        combo.showPopup()
        (dialog,) = seen
        assert dialog.opened_at == "ECC82"
        dialog.browser.select_key("6SC7")
        assert dialog.value() == "6SC7"            # an item of the list
        dialog.browser.select_key("ECC83")
        assert dialog.value() is None              # a row the list lacks

    def test_choosing_sets_the_item_and_sends_the_usual_signal(self, world, monkeypatch):
        texts: List[str] = []
        _drive(monkeypatch, choose="6SC7", seen=[])
        combo = _combo(world)
        combo.currentTextChanged.connect(texts.append)
        combo.showPopup()
        assert combo.currentText() == "6SC7" and texts == ["6SC7"]

    def test_cancel_leaves_the_item_and_sends_nothing(self, world, monkeypatch):
        texts: List[str] = []
        _drive(monkeypatch, choose=None, seen=[])
        combo = _combo(world)
        combo.currentTextChanged.connect(texts.append)
        assert combo.open_picker("") is None
        assert combo.currentText() == "EL84" and texts == []

    def test_typing_on_the_list_opens_the_window_with_the_text(self, world, monkeypatch):
        seen: List[TubePickerDialog] = []
        _drive(monkeypatch, choose=None, seen=seen)
        combo = _combo(world)
        combo.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_E,
                                      Qt.KeyboardModifier.NoModifier, "e"))
        assert len(seen) == 1 and seen[0].browser.search_text() == "e"

    def test_arrow_keys_keep_moving_through_the_list(self, world, monkeypatch):
        seen: List[TubePickerDialog] = []
        _drive(monkeypatch, choose=None, seen=seen)
        combo = _combo(world)
        combo.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Down,
                                      Qt.KeyboardModifier.NoModifier))
        assert seen == [] and combo.currentText() == "ECC82"

    def test_the_hosts_value_of_a_row_reaches_the_list(self, world, monkeypatch):
        _drive(monkeypatch, choose="ECC82", seen=[])
        combo = TubeSelectorCombo(data_loader=lambda: world,
                                  value_of=lambda record: record.model)
        for item in ("EL84", "12AU7"):
            combo.addItem(item)
        combo.showPopup()
        assert combo.currentText() == "12AU7"

    def test_a_restriction_reaches_the_window(self, world, monkeypatch):
        seen: List[TubePickerDialog] = []
        _drive(monkeypatch, choose=None, seen=seen)
        combo = _combo(world)
        combo.set_row_restriction(["EL84", "6SC7"])
        combo.showPopup()
        assert seen[0].browser.shown_keys() == ["6SC7", "EL84"]


class TestTheTableTip:
    def test_only_the_picker_promises_a_double_click(self, world):
        from app.tube_browser import TubeBrowser
        dialog = TubePickerDialog(world, current="EL84", choosable=ITEMS)
        assert dialog.browser.status_label.toolTip() == (
            t("tip.tubes_table") + " " + t("tip.tubes_table_choose"))
        plain = TubeBrowser(world)
        assert plain.status_label.toolTip() == t("tip.tubes_table")
        assert t("tip.tubes_table_choose") not in plain.status_label.toolTip()


class TestTheWindowsLife:
    @pytest.mark.parametrize("choose", ["6SC7", None])
    def test_the_window_is_freed_once_it_closes(self, world, monkeypatch, choose):
        # a child of the main window, kept it would stay alive with its
        # whole browser until the main window closes
        seen: List[TubePickerDialog] = []
        freed: List[TubePickerDialog] = []
        _drive(monkeypatch, choose=choose, seen=seen)
        monkeypatch.setattr(TubePickerDialog, "deleteLater", lambda dialog: freed.append(dialog))
        _combo(world).open_picker("")
        assert len(seen) == 1 and freed == seen

    class _Screen:
        def __init__(self, width: int, height: int) -> None:
            self._free = QRect(0, 0, width, height)

        def availableGeometry(self) -> QRect:  # noqa: N802
            return self._free

    @pytest.mark.parametrize("free, expected", [
        ((1536, 824), (1320, int(824 * 0.9))),     # the user's screen less its taskbar
        ((2560, 1400), (1320, 820)),               # room enough: the window's own size
        ((1200, 700), (1080, 630))])
    def test_the_window_opens_within_the_free_area_of_its_screen(self, free, expected):
        assert dialog_size(self._Screen(*free)) == expected
        assert dialog_size(None) == (1320, 820)

    def test_the_dialog_takes_its_size_from_its_screen(self, world, monkeypatch):
        """The dialog asks the size for the screen it opens on and takes the
        answer (the answer itself is pinned above)."""
        asked = []

        def size_for(screen):
            asked.append(screen)
            return 701, 503

        monkeypatch.setattr("app.tube_picker.dialog_size", size_for)
        dialog = TubePickerDialog(world, current="EL84", choosable=ITEMS)
        assert asked == [dialog.screen()]
        assert (dialog.width(), dialog.height()) == (701, 503)


class TestTheLampPanel:
    def test_the_panel_list_is_the_picker_and_a_choice_reaches_the_panel(
            self, world, monkeypatch):
        chosen: List[str] = []
        _drive(monkeypatch, choose="ECC82", seen=[])
        panel = LampPanel()
        assert isinstance(panel.tube_combo, TubeSelectorCombo)
        panel.tube_combo.set_data_loader(lambda: world)
        panel.set_lamps(world_lamps(), "EL84")
        panel.tube_changed.connect(chosen.append)
        panel.tube_combo.showPopup()
        assert chosen == ["ECC82"] and panel.tube_combo.currentText() == "ECC82"
