"""Tests for CheckableComboBox widget."""


import pytest

from PySide6.QtCore import Qt

from app.checkable_combo import CheckableComboBox
from i18n_setup import t
from lm19.label_formats import NO_VALUE

pytestmark = [pytest.mark.smoke_ui, pytest.mark.usefixtures("qapp")]


@pytest.fixture
def combo():
    c = CheckableComboBox(placeholder="Test")
    yield c
    c.close()


# ═══════════════════════════════════════════════════════════════════
# 1. CREATION
# ═════════════════════════════════════════════════════════════════════

class TestCreation:
    def test_empty_initially(self, combo):
        assert combo.checked_values() == []
        assert combo.checked_keys() == []


# ═══════════════════════════════════════════════════════════════════════
# 2. set_items (float values)
# ═════════════════════════════════════════════════════════════════════

class TestSetItems:
    def test_all_checked_by_default(self, combo):
        combo.set_items([100.0, 200.0])
        assert combo.checked_values() == [100.0, 200.0]

    def test_checked_values_returns_floats(self, combo):
        combo.set_items([150.0])
        vals = combo.checked_values()
        assert vals == [150.0]
        assert isinstance(vals[0], float)

    def test_empty_list(self, combo):
        combo.set_items([])
        assert combo.checked_values() == []
        assert combo._model.rowCount() == 0

    def test_replace_items(self, combo):
        combo.set_items([100.0, 200.0])
        combo.set_items([300.0])
        assert combo._model.rowCount() == 1
        assert combo.checked_values() == [300.0]


# ═══════════════════════════════════════════════════════════════════════
# 3. set_string_items (key/label pairs)
# ══════════════════════════════════════════════════════════════════════

class TestSetStringItems:
    def test_all_checked_when_no_filter(self, combo):
        combo.set_string_items([("a", "Alpha"), ("b", "Beta")])
        assert combo.checked_keys() == ["a", "b"]

    def test_checked_keys_filter(self, combo):
        combo.set_string_items(
            [("a", "Alpha"), ("b", "Beta"), ("c", "Gamma")],
            checked_keys=["a", "c"],
        )
        assert combo.checked_keys() == ["a", "c"]

    def test_empty_checked_keys(self, combo):
        combo.set_string_items(
            [("a", "Alpha"), ("b", "Beta")],
            checked_keys=[],
        )
        assert combo.checked_keys() == []

    def test_none_checked_keys_means_all(self, combo):
        combo.set_string_items(
            [("x", "X"), ("y", "Y")],
            checked_keys=None,
        )
        assert combo.checked_keys() == ["x", "y"]

    def test_empty_items_list(self, combo):
        combo.set_string_items([])
        assert combo.checked_keys() == []


# ════════════════════════════════════════════════════════════════════════
# 4. set_all_checked
# ═════════════════════════════════════════════════════════════════════

class TestSetAllChecked:
    def test_uncheck_all(self, combo):
        combo.set_items([1.0, 2.0, 3.0])
        combo.set_all_checked(False)
        assert combo.checked_values() == []

    def test_recheck_all(self, combo):
        combo.set_items([1.0, 2.0])
        combo.set_all_checked(False)
        combo.set_all_checked(True)
        assert combo.checked_values() == [1.0, 2.0]


# ═════════════════════════════════════════════════════════════════════
# 5. selectionChanged signal
# ══════════════════════════════════════════════════════════════════════

class TestSignals:
    def test_signal_emitted_on_toggle(self, combo):
        combo.set_items([10.0, 20.0])
        received = []
        combo.selectionChanged.connect(lambda: received.append(True))
        # Manually uncheck first item
        item = combo._model.item(0)
        item.setCheckState(Qt.CheckState.Unchecked)
        assert len(received) > 0

    def test_a_click_is_told_of_when_the_view_is_done_with_it(self, combo, qtbot):
        """The view goes on with the row after the tick has changed: an owner
        that makes the list anew in answer took the program down with it, on
        the second click."""
        rows = [("a", "A"), ("b", "B"), ("c", "C")]
        told = []

        def anew() -> None:
            told.append(combo.checked_keys())
            more = [("d", "D")] if len(told) % 2 else []
            combo.set_string_items(rows + more, checked_keys=told[-1])

        combo.set_string_items(rows)
        combo.selectionChanged.connect(anew)
        combo.show()
        for turn, left in enumerate((["a", "c"], ["a"], ["a", "b"], ["a", "b", "c"])):
            combo.showPopup()
            view = combo.view()
            row = view.visualRect(combo.model().index(1 + turn % 2, 0))
            qtbot.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=row.center())
            assert len(told) == turn and combo.checked_keys() == left
            qtbot.waitUntil(lambda: len(told) > turn)
            assert told[-1] == left == combo.checked_keys()
            combo.hidePopup()

    def test_a_list_that_is_the_same_is_left_alone(self, combo):
        for fill, more in ((combo.set_items, ([100.0, 200.0], [100.0, 250.0])),
                           (combo.set_string_items, ([("a", "A"), ("b", "B")], [("a", "A"), ("b", "other")]))):
            same, another = more
            fill(same)
            first = combo.model().item(0)
            fill(same)
            assert combo.model().item(0) is first
            fill(another)
            assert [combo.model().item(row).text() for row in range(2)] == [
                f"{one:g}" if isinstance(one, float) else one[1] for one in another]
        # (a tick taken off is another list: all of them are on in a new one)
        combo.set_items([100.0, 200.0])
        combo.model().item(1).setCheckState(Qt.CheckState.Unchecked)
        combo.set_items([100.0, 200.0])
        assert combo.checked_values() == [100.0, 200.0]

    def test_no_signal_during_set_items(self, combo):
        received = []
        combo.selectionChanged.connect(lambda: received.append(True))
        combo.set_items([10.0, 20.0, 30.0])
        assert len(received) == 0

    def test_no_signal_during_set_string_items(self, combo):
        received = []
        combo.selectionChanged.connect(lambda: received.append(True))
        combo.set_string_items([("a", "A"), ("b", "B")])
        assert len(received) == 0


# ═══════════════════════════════════════════════════════════════════
# 6. Summary text
# ══════════════════════════════════════════════════════════════════════

class TestSummaryText:
    def test_empty_shows_placeholder(self, combo):
        assert combo._summary_text() == "Test"

    def test_all_checked_shows_all(self, combo):
        combo.set_items([1.0, 2.0])
        assert combo._summary_text() == f"Test: {t('plot.All')}"

    def test_none_checked_shows_dash(self, combo):
        combo.set_items([1.0, 2.0])
        combo.set_all_checked(False)
        assert combo._summary_text() == f"Test: {NO_VALUE}"

    def test_partial_shows_values(self, combo):
        combo.set_items([10.0, 20.0, 30.0])
        combo._model.item(1).setCheckState(Qt.CheckState.Unchecked)
        assert combo._summary_text() == "Test: 10, 30"

    def test_every_list_of_the_window_says_only_what_is_chosen_in_it(self, window):
        """Its name stands beside it: "Lamps: All: All" and, with one lamp
        ticked, "All: PS_L1"."""
        lists = window.findChildren(CheckableComboBox)
        assert len(lists) >= 4
        for combo in lists:
            assert combo._summary_text() == t("plot.All")
            combo.set_string_items([("a", "PS_L1"), ("b", "PS_L2")], checked_keys=["a"])
            assert combo._summary_text() == "PS_L1"
            combo.set_all_checked(True)
            assert combo._summary_text() == t("plot.All")
            combo.set_all_checked(False)
            assert combo._summary_text() == NO_VALUE
