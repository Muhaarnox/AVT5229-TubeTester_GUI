"""Smoke tests for ``app/widget_factory.py``.

The number fields of the windows are made by ``make_double_spinbox`` and
``make_int_spinbox``: range, value, step, decimals, suffix, tooltip and
signal are the ones asked for. With them, the table cell that sorts by its
number and the width a button takes from its text.
"""

from __future__ import annotations

from typing import List

import pytest
from PySide6.QtWidgets import QDialog, QDialogButtonBox

from app.widget_factory import (
    FormattedNumericItem, make_double_spinbox, make_int_spinbox, make_radio_box, ok_and_cancel,
)
from i18n_setup import t

pytestmark = pytest.mark.usefixtures("qapp")


class TestFormattedNumericItem:
    """Numeric-sorting table cell with a frozen display string."""

    def test_display_string_frozen(self):
        from PySide6.QtCore import Qt
        item = FormattedNumericItem(-7.0, "-7.0 V")
        assert item.text() == "-7.0 V"  # not float-coerced "-7"
        assert item.data(Qt.ItemDataRole.DisplayRole) == "-7.0 V"
        assert item.data(Qt.ItemDataRole.EditRole) == -7.0  # float for CSV/sort

    def test_lt_numeric_not_lexicographic(self):
        # 2 < 9 < 10 numerically, not "10" < "2" < "9" lexicographically.
        a, b, c = (FormattedNumericItem(2.0, "2"), FormattedNumericItem(9.0, "9"),
                   FormattedNumericItem(10.0, "10"))
        assert a < b < c
        assert not (c < a)

    def test_lt_does_not_recurse_in_mixed_table_sort(self):
        """Sorting a QTableWidget column that mixes FormattedNumericItem with a
        plain item must NOT RecursionError — super().__lt__ re-dispatches into
        this Python override on PySide6. Numeric rows keep numeric order."""
        from PySide6.QtWidgets import QTableWidget, QTableWidgetItem
        from PySide6.QtCore import Qt
        t = QTableWidget(3, 1)
        t.setItem(0, 0, FormattedNumericItem(250.0, "250"))
        t.setItem(1, 0, QTableWidgetItem("—"))   # plain (the recursion trigger)
        t.setItem(2, 0, FormattedNumericItem(150.0, "150"))
        t.sortItems(0, Qt.SortOrder.AscendingOrder)  # RecursionError on buggy super()
        nums = [t.item(r, 0).text() for r in range(3) if t.item(r, 0).text() != "—"]
        assert nums == ["150", "250"]


class TestMakeDoubleSpinbox:
    """Coverage for ``make_double_spinbox`` factory."""

    @pytest.mark.parametrize("least, most, more", [
        (0.0, 100.0, {}), (0.001, 0.902, {"decimals": 3})],
        ids=["whole numbers", "finer than the two decimals a box starts with"])
    def test_range_correct(self, least, most, more) -> None:
        sb = make_double_spinbox(min_val=least, max_val=most, value=0.5, **more)
        assert sb.minimum() == pytest.approx(least)
        assert sb.maximum() == pytest.approx(most)

    def test_default_value(self) -> None:
        sb = make_double_spinbox(min_val=0.0, max_val=10.0, value=3.5)
        assert sb.value() == pytest.approx(3.5)

    def test_step_applied(self) -> None:
        sb = make_double_spinbox(
            min_val=0.0, max_val=10.0, value=5.0, step=0.25,
        )
        assert sb.singleStep() == pytest.approx(0.25)

    def test_decimals_applied(self) -> None:
        sb = make_double_spinbox(
            min_val=0.0, max_val=10.0, value=5.0, decimals=3,
        )
        assert sb.decimals() == 3

    def test_suffix_applied(self) -> None:
        sb = make_double_spinbox(
            min_val=0.0, max_val=10.0, value=5.0, suffix=" kΩ",
        )
        assert sb.suffix() == " kΩ"

    def test_tooltip_via_t(self) -> None:
        """The tooltip is the text of the key, not the key."""
        sb = make_double_spinbox(
            min_val=0.0, max_val=10.0, value=5.0,
            tooltip_key="amp.ra_dc_tip",
        )
        assert sb.toolTip() == t("amp.ra_dc_tip")
        assert sb.toolTip() != "amp.ra_dc_tip"

    def test_signal_connected(self) -> None:
        captured = []

        def on_change(v: float) -> None:
            captured.append(v)

        sb = make_double_spinbox(
            min_val=0.0, max_val=10.0, value=5.0,
            on_change=on_change,
        )
        sb.setValue(7.5)
        assert captured == [7.5]

    def test_fixed_width_applied(self) -> None:
        sb = make_double_spinbox(
            min_val=0.0, max_val=10.0, value=5.0, fixed_width=80,
        )
        assert sb.minimumWidth() == 80
        assert sb.maximumWidth() == 80

    def test_no_optional_args_works(self) -> None:
        sb = make_double_spinbox(min_val=-5.0, max_val=5.0, value=0.0)
        assert sb.value() == pytest.approx(0.0)
        assert sb.suffix() == ""
        assert sb.toolTip() == ""

    def test_value_clamped_to_range(self) -> None:
        sb = make_double_spinbox(min_val=0.0, max_val=10.0, value=999.0)
        # Qt clamps value to range automatically — verify the factory
        # passes through correctly (range first, then value).
        assert sb.value() == pytest.approx(10.0)

    def test_prefix_applied(self) -> None:
        sb = make_double_spinbox(
            min_val=0.0, max_val=1000.0, value=250.0, prefix="Ub ",
        )
        assert sb.prefix() == "Ub "


class TestMakeIntSpinbox:
    """Coverage for ``make_int_spinbox`` factory."""

    def test_range_correct(self) -> None:
        sb = make_int_spinbox(min_val=1, max_val=100, value=50)
        assert sb.minimum() == 1
        assert sb.maximum() == 100

    def test_default_value(self) -> None:
        sb = make_int_spinbox(min_val=0, max_val=20, value=11)
        assert sb.value() == 11

    def test_step_applied(self) -> None:
        sb = make_int_spinbox(min_val=0, max_val=100, value=50, step=5)
        assert sb.singleStep() == 5

    def test_suffix_applied(self) -> None:
        sb = make_int_spinbox(
            min_val=0, max_val=100, value=50, suffix=" %",
        )
        assert sb.suffix() == " %"

    def test_signal_connected(self) -> None:
        captured = []

        def on_change(v: int) -> None:
            captured.append(v)

        sb = make_int_spinbox(
            min_val=0, max_val=100, value=10, on_change=on_change,
        )
        sb.setValue(42)
        assert captured == [42]

    def test_tooltip_via_t(self) -> None:
        """The tooltip is the text of the key, not the key."""
        sb = make_int_spinbox(
            min_val=0, max_val=100, value=10,
            tooltip_key="amp.ra_dc_tip",
        )
        assert sb.toolTip() == t("amp.ra_dc_tip")
        assert sb.toolTip() != "amp.ra_dc_tip"


class TestFitButtonWidth:
    """A button of a crowded row holds its word in every language."""

    def test_the_word_decides_once_it_is_longer(self):
        from PySide6.QtWidgets import QPushButton
        from app.widget_factory import BUTTON_TEXT_MARGIN_PX, fit_button_width
        for text in ("OK", "a word much longer than the place meant for it"):
            button = QPushButton(text)
            fit_button_width(button, at_least=50)
            needed = button.fontMetrics().horizontalAdvance(text) + BUTTON_TEXT_MARGIN_PX
            assert button.minimumWidth() == max(50, needed)
            assert button.maximumWidth() == button.minimumWidth()


class TestWhatDialogsAreMadeOf:

    @pytest.mark.parametrize("button, ends_with", [
        (QDialogButtonBox.StandardButton.Ok, QDialog.DialogCode.Accepted),
        (QDialogButtonBox.StandardButton.Cancel, QDialog.DialogCode.Rejected)])
    def test_each_of_the_two_buttons_closes_it(
            self, button: QDialogButtonBox.StandardButton, ends_with: QDialog.DialogCode) -> None:
        dialog = QDialog()
        ended: List[int] = []
        dialog.finished.connect(ended.append)
        buttons = ok_and_cancel(dialog)
        buttons.button(button).click()
        assert ended == [ends_with.value]

    def test_of_a_box_of_choices_one_is_made_and_each_is_explained(self) -> None:
        box, buttons = make_radio_box("which", ("this", "what this is"), ("that", "what that is"))
        assert box.title() == "which"
        assert [(b.text(), b.toolTip(), b.isChecked()) for b in buttons] == [
            ("this", "what this is", True), ("that", "what that is", False)]
        buttons[1].setChecked(True)
        assert not buttons[0].isChecked()
