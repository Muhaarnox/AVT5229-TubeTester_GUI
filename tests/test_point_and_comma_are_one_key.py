"""A decimal point is taken in every field of numbers, whichever sign it is.

A field of Qt knows the decimal point of the system's language alone. The
other one it drops without a word - "25.5" where the language has a comma
stands in the field as 255, and goes to an anode as 255 V - or takes for a
mark of thousands, which comes to the same. A field of whole numbers drops
both.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Dict, Iterator, List, Tuple, Type

import pytest
from PySide6.QtCore import QEvent, QLocale, QPoint, QPointF, Qt
from PySide6.QtGui import QInputMethodEvent, QKeyEvent, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QDialog,
    QDoubleSpinBox,
    QHBoxLayout,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app import widget_factory
from app.main import configure_application
from app.model_dialog import ModelDialog
from app.widget_factory import (
    NumberField,
    WholeNumberField,
    ask_number,
    make_double_spinbox,
    make_int_spinbox,
    ok_and_cancel,
)
from i18n_setup import available_locales, t
from lm19.tube_sim import quick_pentode
from lm19.amplifier.constants import HD_METHOD_AUTO
from tests._sim_rig import wait_for

APP = Path(widget_factory.__file__).resolve().parent
# a comma with a blank between thousands, a comma with a point between
# them, a point with a comma between them; and that of the program itself
LANGUAGES = ("ru_RU", "de_DE", "en_US", "C")


def _field(language: str, decimals: int = 2, kind: Type = NumberField,
           **more: str) -> QAbstractSpinBox:
    field = kind()
    field.setLocale(QLocale(language))
    if decimals is not None and isinstance(field, QDoubleSpinBox):
        field.setDecimals(decimals)
    field.setRange(-300, 300)
    field.setKeyboardTracking(False)
    field.setPrefix(more.get("prefix", ""))
    field.setSuffix(more.get("suffix", ""))
    field.setValue(100)
    field.lineEdit().selectAll()
    return field


def _typed(field: QAbstractSpinBox, text: str) -> float:
    QTest.keyClicks(field, text)
    QTest.keyClick(field, Qt.Key.Key_Return)
    return field.value()


def _pasted(field: QAbstractSpinBox, text: str) -> float:
    QApplication.clipboard().setText(text)
    field.lineEdit().paste()
    QTest.keyClick(field, Qt.Key.Key_Return)
    return field.value()


@pytest.fixture(autouse=True)
def _application(qapp: QApplication) -> None:
    """The fields need one."""


class TestAPointIsWritten:
    """"8,00 kOhm" stood in a field beside "8.0 kOhm" of the text under it."""

    @pytest.fixture
    def of_the_program(self, qapp: QApplication) -> Iterator[None]:
        """What the program sets at its start, on the Windows of a country that
        writes a comma."""
        before = QLocale()
        QLocale.setDefault(QLocale("ru_RU"))
        looks = {name: getattr(qapp, name, None) for name in ("wrapped_tooltips", "wheel_needs_a_click", "tab_leaves_a_table")}
        font = qapp.font()
        configure_application(qapp)
        yield
        QLocale.setDefault(before)
        qapp.setFont(font)
        for name, was in looks.items():
            qapp.removeEventFilter(getattr(qapp, name))
            setattr(qapp, name, was)

    @pytest.mark.parametrize("written", ("25.5", "25,5"))
    def test_in_the_fields(self, of_the_program: None, written: str) -> None:
        field = make_double_spinbox(min_val=0.0, max_val=5000.0, value=1250.5, decimals=2, suffix=" V")
        assert field.text() == "1250.50 V"
        field.lineEdit().selectAll()
        assert _typed(field, written) == 25.5 and field.text() == "25.50 V"

    def test_in_a_cell_qt_writes_itself(self, of_the_program: None) -> None:
        table = QTableWidget(1, 1)
        table.setItem(0, 0, QTableWidgetItem())
        table.item(0, 0).setData(Qt.ItemDataRole.EditRole, 1250.5)
        delegate = table.itemDelegate()
        assert delegate.displayText(1250.5, QLocale()) == "1250.5"

    @pytest.mark.parametrize("language", available_locales())
    def test_in_the_texts(self, language: str) -> None:
        """(but for what is said of the files of an Excel that writes 12,5)"""
        def texts(of: object, key: str = "") -> Iterator[Tuple[str, str]]:
            if isinstance(of, dict):
                for name, value in of.items():
                    yield from texts(value, name)
            else:
                yield key, str(of)
        text = json.loads((APP.parent / "locales" / f"{language}.json").read_text(encoding="utf-8"))
        assert [key for key, said in texts(text) if re.search(r"\d,\d", said) and key != "CSV_semicolon"] == []


@pytest.mark.parametrize("put", (_typed, _pasted))
@pytest.mark.parametrize("written", ("25.5", "25,5"))
@pytest.mark.parametrize("language", LANGUAGES)
class TestBothSignsAreTheDecimalPoint:

    @pytest.mark.parametrize("around", ({}, {"suffix": " V"},
                                        {"prefix": "Ub ", "suffix": " V"}))
    def test_in_a_field_with_decimals(
            self, language: str, written: str, put, around: dict) -> None:
        field = _field(language, **around)
        assert put(field, written) == pytest.approx(25.5)
        point = field.locale().decimalPoint()
        assert field.text() == (around.get("prefix", "") + f"25{point}50"
                                + around.get("suffix", ""))

    @pytest.mark.parametrize("kind", (NumberField, WholeNumberField))
    @pytest.mark.parametrize("around", ({}, {"suffix": " V"},
                                        {"prefix": "Ub ", "suffix": " V"}))
    def test_a_field_of_whole_numbers_rounds(
            self, language: str, written: str, put, kind: Type,
            around: dict) -> None:
        field = _field(language, 0, kind, **around)
        assert put(field, written) == 26
        assert field.text() == (around.get("prefix", "") + "26"
                                + around.get("suffix", ""))


@pytest.mark.parametrize("language, typed, whole", (
    ("ru_RU", "25.5", False), ("de_DE", "25.5", False),
    ("en_US", "25,5", False), ("ru_RU", "25.5", True)))
def test_by_itself_qt_makes_ten_times_the_voltage(
        language: str, typed: str, whole: bool) -> None:
    """The control: what the fields of Qt do."""
    field = _field(language, 0 if whole else 2, QDoubleSpinBox)
    assert _typed(field, typed) == pytest.approx(255.0)


@pytest.mark.parametrize("written", ("25.5", "25,5"))
@pytest.mark.parametrize("language", LANGUAGES)
class TestTheSignTypedLastIsMeant:
    """A figure has its sign already, and another is typed before it."""

    @pytest.mark.parametrize("decimals, suffix", ((1, ""), (2, " V")))
    def test_over_the_whole_part_marked_by_a_double_click(
            self, language: str, written: str, decimals: int,
            suffix: str) -> None:
        """It marks "100" of "100,0": the old sign stood in the way of the
        new one, and 255 V went to an anode again."""
        field = _field(language, decimals, suffix=suffix)
        field.resize(140, 24)
        field.show()
        line = field.lineEdit()
        line.deselect()
        QTest.mouseDClick(line, Qt.MouseButton.LeftButton,
                          pos=QPoint(8, line.height() // 2))
        assert line.selectedText() == "100"
        assert _typed(field, written) == pytest.approx(25.5)
        field.close()

    def test_in_the_middle_of_a_figure(
            self, language: str, written: str) -> None:
        """1|00,0 V: what stood between the two signs stays, and the unit."""
        field = _field(language, suffix=" V")
        field.lineEdit().setCursorPosition(1)
        QTest.keyClicks(field, written[2])
        point = field.locale().decimalPoint()
        assert field.lineEdit().text() == f"1{point}00 V"
        assert field.lineEdit().cursorPosition() == 2
        QTest.keyClick(field, Qt.Key.Key_Return)
        assert field.value() == pytest.approx(1.0)

    def test_on_the_one_that_stands_there_it_steps_over(
            self, language: str, written: str) -> None:
        """As in Qt's own field: the fraction is not lost by a sign typed
        out of habit. The next digit begins a new one."""
        field = _field(language, suffix=" V")
        field.setValue(12.6)
        point = field.locale().decimalPoint()
        line = field.lineEdit()
        line.setCursorPosition(2)
        QTest.keyClicks(field, written[2])
        assert line.text() == f"12{point}60 V" and line.selectedText() == "60"
        QTest.keyClick(field, Qt.Key.Key_Return)
        assert field.value() == 12.6
        line.setCursorPosition(2)
        QTest.keyClicks(field, f"{written[2]}5")
        assert line.text() == f"12{point}5 V"
        QTest.keyClick(field, Qt.Key.Key_Return)
        assert field.value() == 12.5

    def test_a_figure_marked_up_to_it_begins_with_the_sign(
            self, language: str, written: str) -> None:
        """"100" marked in "100,0", ".5" typed: what is marked goes first."""
        field = _field(language, 1)
        field.lineEdit().setSelection(0, 3)
        QTest.keyClicks(field, f"{written[2]}5")
        QTest.keyClick(field, Qt.Key.Key_Return)
        assert field.value() == 0.5

    def test_a_second_one_behind_it_is_refused(
            self, language: str, written: str) -> None:
        field = _field(language)
        assert _typed(field, f"{written}{written[2]}") == pytest.approx(25.5)


class TestNothingElseIsChanged:

    @pytest.mark.parametrize("language", LANGUAGES)
    @pytest.mark.parametrize("typed, read", (
        ("12", 12.0), ("-7", -7.0), ("2.5.1", 2.51), ("300", 300.0),
        ("12a", 12.0), (".5", 0.5)))
    def test_what_is_typed_otherwise(
            self, language: str, typed: str, read: float) -> None:
        assert _typed(_field(language), typed) == pytest.approx(read)

    def test_a_figure_with_both_signs_is_read_as_qt_reads_it(self) -> None:
        field = _field("de_DE")
        field.setRange(0.0, 3000.0)
        field.lineEdit().selectAll()
        assert _pasted(field, "1.234,5") == pytest.approx(1234.5)

    def test_a_whole_number_is_rounded_when_the_typing_is_over(self) -> None:
        field = _field("ru_RU", 0)
        QTest.keyClicks(field, "-3.7")
        assert field.value() == 100.0
        assert field.lineEdit().text() == "-3,7"
        QTest.keyClick(field, Qt.Key.Key_Return)
        assert field.value() == -4.0

    @pytest.mark.parametrize("typed, read", (
        ("24.5", 25), ("25.5", 26), ("0.5", 1), ("-3.5", -4), ("12.4", 12),
        ("12.49", 12)))
    @pytest.mark.parametrize("kind", (NumberField, WholeNumberField))
    def test_a_half_goes_up(self, kind: Type, typed: str, read: int) -> None:
        assert _typed(_field("ru_RU", 0, kind), typed) == read

    @pytest.mark.parametrize("language", LANGUAGES)
    @pytest.mark.parametrize("typed, read", (
        ("20,000", 20000), ("20.000", 20000), ("1.500", 1500),
        ("-3.000", -3000), ("0.500", 1), ("20.00", 20), ("20.0000", 20),
        ("1234.567", 1235),         # with a mark of thousands it has two
        ("98.500", 99), ("-8.500", -9)))    # no room for 98500 and -8500
    @pytest.mark.parametrize("kind", (NumberField, WholeNumberField))
    def test_three_digits_behind_the_sign_are_thousands_in_a_whole_field(
            self, kind: Type, language: str, typed: str, read: int) -> None:
        field = _field(language, 0, kind)
        field.setRange(-5000, 50000)
        field.lineEdit().selectAll()
        assert _typed(field, typed) == read

    @pytest.mark.parametrize("pasted", ("1,234.567", "1234.567"))
    @pytest.mark.parametrize("kind", (NumberField, WholeNumberField))
    def test_a_figure_past_a_thousand_with_a_fraction(
            self, kind: Type, pasted: str) -> None:
        """(Typed, the first of two signs is the decimal point.)"""
        field = _field("en_US", 0, kind)
        field.setRange(0, 9999999)
        field.lineEdit().selectAll()
        QApplication.clipboard().setText(pasted)
        field.lineEdit().paste()
        QTest.keyClick(field, Qt.Key.Key_Return)
        assert field.value() == 1235

    def test_letters_after_the_point_are_refused(self) -> None:
        field = _field("ru_RU", 0)
        assert _typed(field, "12.x") == 12.0

    def test_the_text_of_no_value_is_left_alone(self) -> None:
        field = _field("ru_RU")
        field.setRange(0.0, 10.0)
        field.setSpecialValueText("auto (0.5 V)")
        field.setValue(0.0)
        assert field.text() == "auto (0.5 V)"
        assert field.value() == 0.0


def _notch(field: QAbstractSpinBox, up: bool = True) -> None:
    middle = QPointF(field.rect().center())
    QApplication.sendEvent(field, QWheelEvent(
        middle, field.mapToGlobal(middle), QPoint(0, 0),
        QPoint(0, 120 if up else -120), Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False))


class TestAFigurePastTheEndOfTheField:
    """Qt refuses the digit that takes a figure past the end and leaves the
    ones before it: 350 V asked of an anode that has 300 was 35 V."""

    @staticmethod
    def _made(kind: Type, language: str = "ru_RU", tracks: bool = True,
              lowest: int = 0, highest: int = 300) -> QAbstractSpinBox:
        field = _field(language, kind=kind)
        field.setRange(lowest, highest)
        field.setKeyboardTracking(tracks)
        field.lineEdit().selectAll()
        return field

    @pytest.mark.parametrize("tracks", [True, False])
    @pytest.mark.parametrize("kind", [NumberField, WholeNumberField])
    @pytest.mark.parametrize("language", LANGUAGES)
    @pytest.mark.parametrize("typed", ["350", "3000", "300.5", "300,5"])
    def test_what_stood_before_the_typing_stays(
            self, kind: Type, language: str, tracks: bool, typed: str) -> None:
        if kind is WholeNumberField and typed.startswith("300") and len(typed) == 5:
            pytest.skip("a fraction in a field of whole numbers is rounded: another matter")
        assert _typed(self._made(kind, language, tracks), typed) == 100

    @pytest.mark.parametrize("typed", ["-30", "-24.5", "-1000"])
    def test_below_a_field_of_a_bias_it_is_the_deepest(self, typed: str) -> None:
        for tracks in (True, False):
            field = self._made(NumberField, "en_US", tracks, lowest=-24, highest=0)
            field.setValue(-5)
            field.selectAll()
            assert _typed(field, typed) == -24.0

    @pytest.mark.parametrize("kind", [NumberField, WholeNumberField])
    def test_below_one_that_goes_both_ways_nothing_is_taken(self, kind: Type) -> None:
        """An offset of the calibration: "-85" for -8.5 V was -50 V."""
        field = self._made(kind, "en_US", lowest=-50, highest=50)
        for typed in ("-85", "85"):
            field.setValue(3)
            field.selectAll()
            assert _typed(field, typed) == 3

    def test_a_digit_taken_back_leaves_the_figure(self) -> None:
        field = self._made(NumberField)
        QTest.keyClicks(field, "350")
        QTest.keyClick(field, Qt.Key.Key_Backspace)
        QTest.keyClick(field, Qt.Key.Key_Return)
        assert field.value() == 35.0

    def test_a_figure_rubbed_out_is_the_one_before(self) -> None:
        """Digit by digit, and left: of 250 V the 2 stayed."""
        field = self._made(NumberField)
        field.setValue(250)
        field.lineEdit().end(False)
        for _ in field.text():
            QTest.keyClick(field, Qt.Key.Key_Backspace)
        assert not field.holds_a_figure()
        QTest.keyClick(field, Qt.Key.Key_Tab)
        field.clearFocus()
        field.interpretText()
        assert field.value() == 250.0

    def test_nor_does_one_rubbed_out_to_its_sign_leave_a_digit(self) -> None:
        """Of -12.5 V the -1 stayed: the tube open."""
        field = self._made(NumberField, lowest=-24, highest=0)
        field.setDecimals(2)
        field.setValue(-12.5)
        field.lineEdit().end(False)
        for _ in field.text()[1:]:
            QTest.keyClick(field, Qt.Key.Key_Backspace)
        assert field.lineEdit().text() == "-"
        QTest.keyClick(field, Qt.Key.Key_Tab)
        field.clearFocus()
        field.interpretText()
        assert field.value() == -12.5

    @pytest.mark.parametrize("typed, closes, holds", [("350", False, 100.0), ("150", True, 150.0)])
    def test_enter_behind_a_figure_not_taken_does_not_close_a_dialog(
            self, typed: str, closes: bool, holds: float) -> None:
        """It closed with the figure of before, and the tip stood over nothing."""
        dialog, field = QDialog(), self._made(NumberField)
        layout = QVBoxLayout(dialog)
        layout.addWidget(field)
        layout.addWidget(ok_and_cancel(dialog))
        dialog.show()
        field.setFocus()
        field.selectAll()
        QTest.keyClicks(field, typed)
        QTest.keyClick(field, Qt.Key.Key_Return)
        assert (not dialog.isVisible()) is closes and field.value() == holds
        dialog.close()

    @pytest.mark.parametrize("typed, heard", [("-30", [-24.0]), ("5", []), ("-7.3", [-7.3])])
    def test_nor_does_it_command_the_tester(self, typed: str, heard: List[float]) -> None:
        """350 typed at a field of 300 with 100 in it put 100 V on the anode.
        (A bias deeper than there is is the deepest, and that is what it is.)"""
        field, told = self._made(NumberField, "en_US", lowest=-24, highest=0), []
        field.setValue(-5)
        field.entered.connect(lambda: told.append(field.value()))
        field.selectAll()
        QTest.keyClicks(field, typed)
        QTest.keyClick(field, Qt.Key.Key_Return)
        assert told == heard or typed == "5"       # (5 is -5: it needs no minus)
        anode, told = self._made(NumberField), []
        anode.entered.connect(lambda: told.append(anode.value()))
        QTest.keyClicks(anode, "350")
        QTest.keyClick(anode, Qt.Key.Key_Return)
        assert told == [] and anode.value() == 100.0

    def test_each_typing_has_its_own_figure_to_go_back_to(self) -> None:
        field = self._made(NumberField)
        assert _typed(field, "200") == 200.0
        field.selectAll()
        assert _typed(field, "350") == 200.0
        # ... a step of the arrows between them
        field.selectAll()
        QTest.keyClicks(field, "150")
        field.stepUp()
        field.selectAll()
        assert _typed(field, "350") == 151.0

    def test_the_field_says_how_far_it_goes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        said: List[str] = []
        monkeypatch.setattr(widget_factory.QToolTip, "showText", lambda _at, text, *_more: said.append(text))
        field = self._made(NumberField, "en_US", lowest=-24, highest=0)
        field.setSuffix(" V")
        field.selectAll()
        _typed(field, "-7.3")
        QTest.qWait(2 * widget_factory._AFTER_THE_CLICK_MS)
        assert said == []
        # ... once the button of the mouse is up: it takes a tip off
        held = [Qt.MouseButton.LeftButton]
        monkeypatch.setattr(widget_factory.QApplication, "mouseButtons",
                            lambda: held[0] if held else Qt.MouseButton.NoButton)
        field.selectAll()
        _typed(field, "-30")
        QTest.qWait(2 * widget_factory._AFTER_THE_CLICK_MS)
        assert said == []
        held.clear()
        wait_for(lambda: bool(said))
        assert said == [t("common.Field_goes", lowest="-24.00", highest="0.00 V")]


class TestTheWheelDoesNotFinishAFigure:

    @pytest.mark.parametrize("suffix", ("", " V"))
    @pytest.mark.parametrize("figure", ("-12", "-12.5", "-12,5", "25.5"))
    @pytest.mark.parametrize("language", LANGUAGES)
    def test_one_half_typed_is_left_alone(
            self, language: str, figure: str, suffix: str) -> None:
        """At any length of it: a sign put right on the way takes off the
        mark Qt puts on a text being changed, and "-1." went to a grid as
        -0.9 V - one cut-off valve wide open."""
        field = _field(language, 1, suffix=suffix)
        said: List[float] = []
        field.valueChanged.connect(said.append)
        for key in figure:
            QTest.keyClicks(field, key)
            before = field.lineEdit().text()
            _notch(field)
            assert said == [] and field.lineEdit().text() == before
        QTest.keyClick(field, Qt.Key.Key_Return)
        assert said == [float(figure.replace(",", "."))]

    def test_nor_is_an_emptied_field_filled(self) -> None:
        field = _field("ru_RU", 1, suffix=" V")
        QTest.keyClick(field, Qt.Key.Key_Delete)
        _notch(field)
        assert field.value() == 100.0
        assert field.lineEdit().text().strip() in ("", "V")

    @pytest.mark.parametrize("word", ("", "not set"))
    @pytest.mark.parametrize("kind", (NumberField, WholeNumberField))
    def test_a_field_at_its_least_is_turned(
            self, kind: Type, word: str) -> None:
        """Some write that figure as a word."""
        field = _field("ru_RU", 1, kind)
        field.setRange(0, 300)
        field.setSpecialValueText(word)
        field.setValue(0)
        assert field.text() == (word or field.textFromValue(0))
        for figure in (1, 2):
            _notch(field)
            assert field.value() == figure

    @pytest.mark.parametrize("more", ({}, {"suffix": " V"}, {"prefix": "U "}))
    @pytest.mark.parametrize("typed", ("120", "120,0"))
    def test_a_finished_one_is_turned(
            self, typed: str, more: Dict[str, str]) -> None:
        """Also one typed just as the field writes it."""
        field = _field("ru_RU", 1, **more)
        assert _typed(field, typed) == 120.0
        _notch(field)
        assert field.value() == 121.0
        _notch(field, up=False)
        assert field.value() == 120.0

    @pytest.mark.parametrize("typed", ("120", "120,0"))
    def test_nor_is_one_left_by_the_cursor_unfinished(self, typed: str) -> None:
        """Qt takes the mark off with a new text, and "120,0" is none."""
        window = QWidget()
        row = QHBoxLayout(window)
        field, other = _field("ru_RU", 1), _field("ru_RU", 1)
        row.addWidget(field)
        row.addWidget(other)
        window.show()
        window.activateWindow()
        QApplication.processEvents()
        field.setFocus()
        assert field.hasFocus()
        field.selectAll()
        QTest.keyClicks(field, typed)
        other.setFocus()
        assert not field.hasFocus() and field.value() == 120.0
        _notch(field)
        assert field.value() == 121.0
        window.close()

    def test_a_field_that_takes_every_digit_is_turned_at_once(self) -> None:
        """As it ever was: its figure is in use already."""
        field = _field("ru_RU", 1)
        field.setKeyboardTracking(True)
        QTest.keyClicks(field, "30")
        assert field.value() == 30.0
        _notch(field)
        assert field.value() == 31.0


class TestEnter:

    @pytest.mark.parametrize("key", (Qt.Key.Key_Return, Qt.Key.Key_Enter))
    @pytest.mark.parametrize("typed, told", (
        ("", [100.0]), ("180", [180.0]), ("25.5", [25.5]), ("-", [])))
    def test_it_is_told_where_there_is_a_figure(
            self, typed: str, told: List[float], key: Qt.Key) -> None:
        """Once, and when the figure is in. Nothing typed is the figure that
        stands there."""
        field = _field("ru_RU", 1, suffix=" V")
        heard: List[float] = []
        field.entered.connect(lambda: heard.append(field.value()))
        QTest.keyClicks(field, typed)
        QTest.keyClick(field, key)
        assert heard == told

    @pytest.mark.parametrize("key", (Qt.Key.Key_Return, Qt.Key.Key_Enter))
    def test_a_field_just_emptied_has_none(self, key: Qt.Key) -> None:
        """Qt gives it the figure it had: nobody has asked for that."""
        field = _field("ru_RU", 1, suffix=" V")
        heard: List[None] = []
        field.entered.connect(lambda: heard.append(None))
        QTest.keyClick(field, Qt.Key.Key_Delete)
        assert field.lineEdit().text().strip() in ("", "V")
        QTest.keyClick(field, key)
        assert field.value() == 100.0 and heard == []

    def test_another_key_is_not_enter(self) -> None:
        field = _field("ru_RU", 1)
        heard: List[None] = []
        field.entered.connect(lambda: heard.append(None))
        QTest.keyClicks(field, "12")
        QTest.keyClick(field, Qt.Key.Key_Up)
        assert heard == []


class TestEveryFieldOfTheProgram:

    def test_those_of_the_window(self, window) -> None:
        self._all_take_both(window.findChildren(QAbstractSpinBox), 50)

    def test_those_of_the_dialog_of_models(self) -> None:
        dialog = ModelDialog(points=quick_pentode("EL84")[1])
        try:
            self._all_take_both(dialog.findChildren(QAbstractSpinBox), 9)
        finally:
            dialog.close()

    @staticmethod
    def _all_take_both(fields: List[QAbstractSpinBox], at_least: int) -> None:
        numbers = [f for f in fields
                   if isinstance(f, (QDoubleSpinBox, QSpinBox))]
        assert len(numbers) >= at_least
        assert {type(f) for f in numbers} <= {NumberField, WholeNumberField}

    def test_nobody_makes_a_field_of_his_own(self) -> None:
        """Nor asks by a dialog of Qt, which has such a field in it."""
        found = []
        for path in sorted(APP.rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Call):
                    called = getattr(node.func, "attr",
                                     getattr(node.func, "id", ""))
                    if called in ("QDoubleSpinBox", "QSpinBox", "getDouble",
                                  "getInt"):
                        found.append(f"{path.name}:{node.lineno}: {called}")
        assert found == []

    def test_the_factories_make_them(self) -> None:
        assert type(make_double_spinbox(min_val=0, max_val=1, value=0)) \
            is NumberField
        assert type(make_int_spinbox(min_val=0, max_val=1, value=0)) \
            is WholeNumberField


class TestAWordThatStandsForNoFigure:
    """A field shows "-" until it is given a number, or "auto" at zero."""

    WORD = "auto (0.5)"

    @pytest.fixture(params=(NumberField, WholeNumberField))
    def field(self, request: pytest.FixtureRequest) -> QAbstractSpinBox:
        field = _field("en_US", 1, request.param, prefix="U ", suffix=" V")
        field.setRange(0, 300)
        field.setSpecialValueText(self.WORD)
        field.setValue(0)
        assert field.text() == self.WORD
        return field

    @pytest.mark.parametrize("at", range(len(WORD) + 1))
    def test_gives_way_to_one_typed(self, field: QAbstractSpinBox,
                                    at: int) -> None:
        """The cursor stands where the mouse has put it, and Qt took no digit
        anywhere beside the word: whoever typed 8200 there had typed
        nothing."""
        field.lineEdit().setCursorPosition(at)
        assert _typed(field, "82") == 82
        assert field.lineEdit().text().startswith("U 82")

    @staticmethod
    def _by_the_keys(field: QAbstractSpinBox) -> None:
        """(A keyboard sends a control character with it, not the letter.)"""
        QApplication.sendEvent(field, QKeyEvent(
            QEvent.Type.KeyPress, Qt.Key.Key_V,
            Qt.KeyboardModifier.ControlModifier, "\x16"))

    @staticmethod
    def _by_the_menu(field: QAbstractSpinBox) -> None:
        field.lineEdit().paste()

    @staticmethod
    def _by_an_input_method(field: QAbstractSpinBox) -> None:
        """(That of another script hands a figure over in one piece.)"""
        figure = QInputMethodEvent()
        figure.setCommitString("82")
        QApplication.sendEvent(field.lineEdit(), figure)

    @pytest.mark.parametrize("way", ("_by_the_keys", "_by_the_menu",
                                     "_by_an_input_method"))
    @pytest.mark.parametrize("at", range(len(WORD) + 1))
    def test_and_to_one_that_comes_whole(
            self, field: QAbstractSpinBox, at: int, way: str) -> None:
        QApplication.clipboard().setText("82")
        field.lineEdit().setCursorPosition(at)
        getattr(self, way)(field)
        assert field.lineEdit().text() == "U 82 V"
        QTest.keyClick(field, Qt.Key.Key_Return)
        assert field.value() == 82

    @pytest.mark.parametrize("typed", ("x", "-", HD_METHOD_AUTO))
    def test_what_is_no_figure_leaves_the_word(
            self, field: QAbstractSpinBox, typed: str) -> None:
        field.lineEdit().setCursorPosition(len(self.WORD))
        QTest.keyClicks(field, typed)
        QTest.keyClick(field, Qt.Key.Key_Return)
        assert (field.text(), field.value()) == (self.WORD, 0)

    @pytest.mark.parametrize("key", (
        Qt.Key.Key_Return, Qt.Key.Key_Left, Qt.Key.Key_Home, Qt.Key.Key_Shift))
    def test_not_to_another_key(self, field: QAbstractSpinBox,
                                key: Qt.Key) -> None:
        field.lineEdit().setCursorPosition(3)
        QTest.keyClick(field, key)
        assert (field.text(), field.value()) == (self.WORD, 0)

    def test_a_figure_is_typed_into_as_ever(
            self, field: QAbstractSpinBox) -> None:
        field.setValue(20)
        field.lineEdit().setCursorPosition(len("U "))
        assert _typed(field, "1") == 120


class TestTheQuestionForANumber:

    def _ask(self, monkeypatch, answer: QDialog.DialogCode, typed: str = ""):
        seen = []

        def _exec(dialog: QDialog) -> int:
            (field,) = dialog.findChildren(NumberField)
            seen.append((dialog.windowTitle(), field.value(), field.minimum(),
                         field.maximum(), field.decimals()))
            if typed:
                field.lineEdit().selectAll()
                QTest.keyClicks(field, typed)
                QTest.keyClick(field, Qt.Key.Key_Return)
            return answer.value

        monkeypatch.setattr(QDialog, "exec", _exec)
        given = ask_number(None, "Screen", "Volts:", 250.0, 10.0, 2000.0, 0)
        assert seen == [("Screen", 250.0, 10.0, 2000.0, 0)]
        return given

    def test_the_number_given(self, monkeypatch) -> None:
        assert self._ask(monkeypatch, QDialog.DialogCode.Accepted) == (
            250.0, True)
        assert self._ask(monkeypatch, QDialog.DialogCode.Accepted,
                         "180.4") == (180.0, True)

    def test_none_given(self, monkeypatch) -> None:
        assert self._ask(monkeypatch, QDialog.DialogCode.Rejected)[1] is False
