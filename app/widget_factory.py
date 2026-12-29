"""Reusable Qt widget factories.

A field of numbers is made by one of two factories: they give it the
project's standard properties (range, value, step, decimals, suffix,
tooltip via ``t()``, the slot of its ``valueChanged``, a fixed width) and
its two decimal signs.

Usage:

    self.ub_spin = make_double_spinbox(
        min_val=50.0, max_val=600.0, value=250.0,
        step=10.0, suffix=" V",
        tooltip_key="amp.ub_tip",
        on_change=self._on_setting_changed,
    )

The decimals come before the range and the value, which Qt rounds to those
the field has; the slot comes last: the first value is no change.
"""

from __future__ import annotations

import math
import re
from typing import Any, Callable, Collection, Dict, Iterable, List, Optional, Tuple

from PySide6.QtCore import QPoint, QRect, Qt, QTimer, Signal
from PySide6.QtGui import QKeyEvent, QPaintEvent, QResizeEvent, QValidator, QWheelEvent
from PySide6.QtWidgets import (
    QAbstractButton, QApplication, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QGroupBox, QLabel,
    QLineEdit, QPushButton, QRadioButton, QSizePolicy, QSpinBox, QStyle, QStyleOptionGroupBox, QStylePainter,
    QTableWidget, QTableWidgetItem, QToolTip, QVBoxLayout, QWidget,
)

from app.ui_theme import STYLE_INPUT_WARN
from i18n_setup import t
from lm19.label_formats import MAY_BREAK, NO_VALUE

# ── module local constants ──
# Gap between a group-box title text and the button placed after it.
TITLE_ROW_BUTTON_GAP_PX = 8
# What a push button needs beside its text: the frame and a margin each side.
BUTTON_TEXT_MARGIN_PX = 16
# A tip is taken off by the focus that leaves the field and by a button of the
# mouse: what a field has to say waits for both to be over.
_AFTER_THE_CLICK_MS = 150
_ENTER = (Qt.Key.Key_Return, Qt.Key.Key_Enter)
# What is no figure yet: around one, before it and in it.
_SIGNS = " +-.,"
# A field nobody has touched for so long is left alone: the next figure, or the
# next step of its arrow, comes sooner.
LEFT_ALONE_MS = 250
# A figure written in thousands: 20,000.
_IN_THOUSANDS = re.compile(r"-?[1-9]\d{0,2}\D\d{3}")


def fit_button_width(button: QPushButton, at_least: int) -> None:
    """Fix the width of a button of a crowded row: ``at_least`` pixels, and
    more where the word of the language is longer ("Save" is twice as long
    in some)."""
    text = button.fontMetrics().horizontalAdvance(button.text())
    button.setFixedWidth(max(at_least, text + BUTTON_TEXT_MARGIN_PX))


def prefer_width(combo: QComboBox, least: int, preferred: int, most: int) -> None:
    """A list of a crowded row: *preferred* pixels wide while there is room,
    and no narrower than *least*, whatever it holds."""
    combo.setMinimumWidth(least)
    combo.setMaximumWidth(most)
    combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(1)
    of_a_sign = combo.fontMetrics().horizontalAdvance("X")
    combo.setMinimumContentsLength(1 + max(0, preferred - combo.sizeHint().width()) // of_a_sign)


class _EitherDecimalPoint:
    """A field of numbers in which the point and the comma are one sign.

    Qt takes the decimal point of the system's language and drops the other
    one without a word, or takes it for a mark of thousands: in a field of Qt
    whose point is a comma "25.5" is 255 V. A field of whole numbers drops both;
    this one takes the figure as it is written, and rounds it when the typing
    is over.

    Qt drops the digit that takes a figure past the end of the field as well:
    "350" for an anode that goes up to 300 V is 35 V, and "-30" for a grid that
    goes down to -24 V is -3 V, the tube wide open. Here such a figure may be
    typed, and is none when the typing is over: what stood before it stays -
    for a grid the deepest bias there is -, and the field says how far it goes.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # what stood in the field when the typing that goes on began
        self._stood: Optional[float] = None
        self.lineEdit().textEdited.connect(self._typing_begins)
        self.editingFinished.connect(self._typing_is_over)

    def _typing_begins(self, _text: str) -> None:
        if self._stood is None:
            self._stood = self.value()

    def _typing_is_over(self) -> None:
        self._stood = None

    def stepBy(self, steps: int) -> None:
        super().stepBy(steps)
        self._typing_is_over()

    def _whole(self) -> bool:
        return not getattr(self, "decimals", lambda: 0)()

    def _number_in(self, text: str) -> str:
        return text.removeprefix(self.prefix()).removesuffix(self.suffix())

    def _with_one_point(self, text: str, pos: int) -> str:
        """``text`` with the decimal point of the language, and one of it.

        Typed further left than the one that stands there, it is the one
        meant: the old one goes, and what was behind it. The unit is put
        back by Qt.
        """
        point = self.locale().decimalPoint()
        other = "," if point == "." else "."
        before, typed, after = text[:max(pos - 1, 0)], text[:pos][-1:], text[pos:]
        if typed in (point, other) and point in after:
            return before + point + after[:after.index(point)]
        return text if point in text else text.replace(other, point)

    def _without_the_word(self, text: str, pos: int) -> Tuple[str, int]:
        """What was typed or pasted into the word that stands for no figure,
        without the word. (Beside it Qt takes no digit, and says nothing.)"""
        word, written = self.specialValueText(), self._number_in(text)
        added = len(written) - len(word)
        if word and added > 0:
            for at in range(len(word) + 1):
                if written.startswith(word[:at]) and written.endswith(word[at:]):
                    figure = self.prefix() + written[at:at + added]
                    return figure + self.suffix(), len(figure)
        return text, pos

    def _with_its_minus(self, text: str, pos: int) -> Tuple[str, int]:
        """A figure typed without a sign into a field that holds none above
        zero - the bias of a grid - is one below it. (Qt refuses it digit by
        digit, and says nothing.)"""
        if self.maximum() > 0 or self.minimum() >= 0:
            return text, pos
        figure = self._number_in(text)
        number, read = self.locale().toDouble(figure)
        if not read or number <= 0 or not figure[:1].isdigit():
            return text, pos
        return self.prefix() + "-" + text.removeprefix(self.prefix()), pos + 1

    def _past_the_end(self, text: str) -> Optional[float]:
        """The figure in a text, where the field does not go as far as that."""
        number, read = self.locale().toDouble(self._number_in(text).strip())
        return number if read and not self.minimum() <= number <= self.maximum() else None

    def _is_a_bias_too_deep(self, number: float) -> bool:
        """... below the end of a field that holds nothing above zero, a grid's:
        the deepest there is, is taken for it. (Of a correction that goes both
        ways no end is the safe one.)"""
        return self.maximum() <= 0 and number < self.minimum()

    def _instead_of(self, number: float) -> float:
        """What a field that does not go as far as ``number`` holds after it."""
        if self._is_a_bias_too_deep(number):
            return self.minimum()
        return self.value() if self._stood is None else self._stood

    def _is_refused(self) -> bool:
        """The figure in the line of text is not taken: the field does not go
        as far, and what stood before comes back in its place."""
        beyond = self._past_the_end(self._with_one_point(self.lineEdit().text(), 0))
        return beyond is not None and not self._is_a_bias_too_deep(beyond)

    def _say_how_far_it_goes(self) -> None:
        """Beneath the field, once whoever typed is where they were going:
        "350" left for the button beside it sent the 100 V of before without
        a word."""
        if QApplication.mouseButtons() != Qt.MouseButton.NoButton:
            QTimer.singleShot(_AFTER_THE_CLICK_MS, self, self._say_how_far_it_goes)
            return
        lowest, highest = (self.textFromValue(end) for end in (self.minimum(), self.maximum()))
        QToolTip.showText(self.mapToGlobal(QPoint(0, self.height())), t(
            "common.Field_goes", lowest=lowest, highest=highest + self.suffix()), self)

    def validate(self, text: str, pos: int) -> Tuple[QValidator.State, str, int]:
        text, pos = self._without_the_word(text, pos)
        text = self._with_one_point(text, pos)
        text, pos = self._with_its_minus(text, pos)
        state, text, pos = super().validate(text, pos)
        if state == QValidator.State.Invalid and self._past_the_end(text) is not None:
            state = QValidator.State.Intermediate
        if state == QValidator.State.Invalid and self._whole():
            whole, point, rest = self._number_in(text).partition(
                self.locale().decimalPoint())
            if point and (not rest or rest.isdigit()):
                without, *_ = super().validate(
                    self.prefix() + whole + self.suffix(), len(text))
                if without != QValidator.State.Invalid:
                    state = QValidator.State.Intermediate
        return state, text, pos

    def fixup(self, text: str) -> str:
        text = self._with_one_point(text, len(text))
        if self._stood is not None and not self._number_in(text).strip(_SIGNS):
            # (emptied figure by figure, to its sign at least: Qt gives back the
            # last one left, the 2 of 250 V, the -1 of a bias of -12)
            return self.prefix() + self.textFromValue(self._stood) + self.suffix()
        beyond = self._past_the_end(text)
        if beyond is not None:
            QTimer.singleShot(_AFTER_THE_CLICK_MS, self, self._say_how_far_it_goes)
            return self.prefix() + self.textFromValue(self._instead_of(beyond)) + self.suffix()
        if self._whole():
            figure = self._number_in(text).strip()
            number, read = self.locale().toDouble(figure)
            if read:
                # thousands where the field has room for them: 25.500 V is
                # no 25500 V
                if (_IN_THOUSANDS.fullmatch(figure) and
                        self.minimum() <= 1000 * number <= self.maximum()):
                    number *= 1000
                # a half goes up, as one expects, not to the even number
                rounded = math.copysign(math.floor(abs(number) + 0.5), number)
                return (self.prefix() + self.textFromValue(int(rounded))
                        + self.suffix())
        return super().fixup(text)

    def holds_a_figure(self) -> bool:
        """There is a number in the line of text, finished or not: not in a
        field just emptied, to which Qt gives the figure before back."""
        text = self._with_one_point(self.lineEdit().text(), 0)
        return self.locale().toDouble(self._number_in(text).strip())[1]

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """Typed on the decimal point that stands there, either sign steps
        over it, as in Qt's own field, and marks the fraction behind it: the
        next digit begins a new one, and without one the old one stays. (A
        double click marks the whole part alone: 25.5 typed over "100,0"
        was 255,0.) Enter behind a figure that is not taken stays in the field:
        a dialog took it for its button, and closed with the figure of before."""
        line = self.lineEdit()
        text, at = line.text(), line.cursorPosition()
        if (event.text() in (".", ",") and not line.hasSelectedText()
                and text[at:at + 1] == self.locale().decimalPoint()):
            end = len(text.removesuffix(self.suffix()))
            line.setSelection(at + 1, end - (at + 1))
            event.accept()
            return
        refused = event.key() in _ENTER and self._is_refused()
        super().keyPressEvent(event)
        if refused:
            event.accept()

    def _is_being_typed_in(self) -> bool:
        """What stands in the line of text is not the figure of the field.
        (Qt's own mark of a change is gone with a point put right.)"""
        special = self.specialValueText()
        written = (special if special and self.value() == self.minimum()
                   else self.prefix() + self.textFromValue(self.value())
                   + self.suffix())
        return self.lineEdit().text() != written

    def wheelEvent(self, event: QWheelEvent) -> None:
        """A notch of the wheel ends the typing. In a field that waits for
        the figure to be finished it is not for the wheel to finish it:
        "-1" on the way to "-12" went to a grid as -1.1 V."""
        if not self.keyboardTracking() and self._is_being_typed_in():
            event.accept()
            return
        super().wheelEvent(event)


class NumberField(_EitherDecimalPoint, QDoubleSpinBox):
    """``QDoubleSpinBox`` that takes a point and a comma alike."""

    entered = Signal()      # Enter, with a figure in the field that it takes

    def keyPressEvent(self, event: QKeyEvent) -> None:
        entered = event.key() in _ENTER and self.holds_a_figure() and not self._is_refused()
        super().keyPressEvent(event)
        if entered:
            self.entered.emit()


class WholeNumberField(_EitherDecimalPoint, QSpinBox):
    """``QSpinBox`` that takes a point and a comma alike, and rounds."""


def ok_and_cancel(dialog: QDialog) -> QDialogButtonBox:
    """The two buttons a dialog is closed by."""
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                               | QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    return buttons


def make_radio_box(title: str, *options: Tuple[str, str]) -> Tuple[QGroupBox, List[QRadioButton]]:
    """A titled box of radio buttons, each by its text and its tooltip; the
    first one is chosen."""
    box = QGroupBox(title)
    layout = QVBoxLayout(box)
    buttons: List[QRadioButton] = []
    for text, tooltip in options:
        button = QRadioButton(text)
        button.setToolTip(tooltip)
        button.setChecked(not buttons)
        layout.addWidget(button)
        buttons.append(button)
    return box, buttons


def ask_number(parent: Optional[QWidget], title: str, label: str,
               value: float, min_val: float, max_val: float,
               decimals: int) -> Tuple[float, bool]:
    """Ask for one number: the number and whether it was given.

    Takes what ``QInputDialog.getDouble`` takes; the field of that one
    knows the decimal point of the system's language alone.
    """
    dialog = QDialog(parent)
    dialog.setWindowTitle(title)
    field = make_double_spinbox(min_val=min_val, max_val=max_val, value=value,
                                decimals=decimals)
    field.setToolTip(label)
    field.selectAll()
    layout = QVBoxLayout(dialog)
    for widget in (QLabel(label), field, ok_and_cancel(dialog)):
        layout.addWidget(widget)
    given = dialog.exec() == QDialog.DialogCode.Accepted
    return field.value(), given


class SearchField(QLineEdit):
    """The search above a table: a regular expression or, while what is typed
    is no finished one ("L1 ("), that text itself - the names people give hold
    brackets. Taken for nothing, it left every row in sight, as if all of them
    had been found. The field says when it looks for the text."""

    def __init__(self, help_text: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._help = help_text
        self._pattern: Optional[re.Pattern] = None
        self.setClearButtonEnabled(True)
        # (the first to hear of a change: who else listens asks ``pattern``)
        self.textChanged.connect(self._read)
        self._read("")

    def pattern(self) -> Optional[re.Pattern]:
        """What is looked for; ``None`` - nothing, and everything is shown."""
        return self._pattern

    def _read(self, _text: str) -> None:
        wanted, finished = self.text().strip(), True
        try:
            self._pattern = re.compile(wanted, re.IGNORECASE) if wanted else None
        except re.error:
            self._pattern, finished = re.compile(re.escape(wanted), re.IGNORECASE), False
        self.setStyleSheet("" if finished else STYLE_INPUT_WARN)
        self.setToolTip(self._help if finished else "\n\n".join((t("common.Search_as_text"), self._help)))


def rows_selected_in_sight(table: QTableWidget) -> List[int]:
    """The selected rows the filters of the table leave in sight, from
    the top.

    "Select all", and a range drawn over a filtered table, take the hidden
    rows too: an action on the selection — deleting the files of the
    records among them — would reach rows the user does not see.
    """
    rows = {index.row() for index in table.selectionModel().selectedRows()}
    return sorted(row for row in rows if not table.isRowHidden(row))


class TitleRowButtonGroupBox(QGroupBox):
    """``QGroupBox`` with a small button in the title row, right after
    the title text.

    Qt has no title-row widget API for ``QGroupBox`` (the built-in
    checkbox via ``setCheckable`` is the only native occupant), so the
    button is a plain child repositioned on every resize. It uses
    otherwise-empty header space: zero extra rows or columns in the
    content layout, so the box loses a whole button row of height
    compared to placing the button in the grid.

    The title rectangle comes from the style (``SC_GroupBoxLabel``),
    not from font arithmetic — indents differ between styles.
    """

    def __init__(self, title: str, button: QPushButton,
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(title, parent)
        self._title_btn = button
        button.setParent(self)
        button.resize(button.sizeHint())

    def title_label_rect(self) -> QRect:
        opt = QStyleOptionGroupBox()
        self.initStyleOption(opt)
        return self.style().subControlRect(
            QStyle.ComplexControl.CC_GroupBox, opt,
            QStyle.SubControl.SC_GroupBoxLabel, self)

    def _place_title_button(self) -> None:
        rect = self.title_label_rect()
        btn = self._title_btn
        btn.resize(btn.sizeHint())
        y = rect.y() + (rect.height() - btn.height()) // 2
        btn.move(rect.right() + TITLE_ROW_BUTTON_GAP_PX, max(0, y))

    def setTitle(self, title: str) -> None:  # noqa: N802 (Qt override)
        """(The button follows the end of the title.)"""
        super().setTitle(title)
        self._place_title_button()

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 (Qt override)
        # Covers the hidden-construction flow too: Qt delivers the
        # deferred resize on first show, so no showEvent override is
        # needed (verified — a show-only pin passes without one).
        super().resizeEvent(event)
        self._place_title_button()


def _sorted_downwards(item: QTableWidgetItem) -> bool:
    """Whether the table of a cell is being sorted with its largest first: the
    header says so before the rows move (of ``sortItems``, which moves them
    first, only where the table keeps itself sorted)."""
    table = item.tableWidget()
    return (table is not None
            and table.horizontalHeader().sortIndicatorOrder() == Qt.SortOrder.DescendingOrder)


class FormattedTextItem(QTableWidgetItem):
    """Table item with a frozen display string and a SEPARATE sort string.

    Plain ``QTableWidgetItem`` aliases DisplayRole and EditRole to one
    storage slot — ``setText(short)`` after ``setData(EditRole, full)``
    silently clobbers the sort key (Mfg "1955-06" displayed as
    "55-06" sorted AFTER "26-07"). This twin of ``FormattedNumericItem``
    keeps the short display and sorts ``__lt__`` on the full string.
    """

    def __init__(self, full: str, display: str) -> None:
        super().__init__()
        self._full = full
        self._display = display
        super().setData(Qt.ItemDataRole.DisplayRole, display)

    def data(self, role: int) -> object:  # type: ignore[override]
        if role == Qt.ItemDataRole.EditRole:
            return self._full
        return super().data(role)

    def text(self) -> str:  # noqa: D102 — Qt override
        return self._display

    def __lt__(self, other: "QTableWidgetItem") -> bool:
        if isinstance(other, NoValueItem):
            return not _sorted_downwards(self)
        other_key = other.data(Qt.ItemDataRole.EditRole)
        return self._full < str(other_key if other_key is not None else "")


class NoValueItem(QTableWidgetItem):
    """The cell of a row that has no value in a column: shown as a dash,
    and sorted as one thing — after every value, whichever end of the column
    stands first: sorted downwards for its best figures, a table that opens
    with a screen of dashes shows none.

    A plain item with a dash for its text compares as a STRING with the
    numbers beside it, while a numeric item compares its number with a
    text that is none: the two orders disagree, and a column of numbers
    and dashes does not sort at all — upwards and downwards it came out
    the same.
    """

    def __init__(self) -> None:
        super().__init__(NO_VALUE)

    def __lt__(self, other: "QTableWidgetItem") -> bool:
        # never before a value: downwards the least of all stands last
        return _sorted_downwards(self) and not isinstance(other, NoValueItem)


class FormattedNumericItem(QTableWidgetItem):
    """Numeric table cell with a frozen display string AND numeric sorting.

    Qt's default ``QTableWidgetItem`` coerces ``text()`` from the numeric
    ``EditRole`` (stripping trailing zeros: ``-7.0`` → ``-7``) and, worse,
    sorts by the DisplayRole STRING — so numeric columns sort lexicographically
    (``"10" < "2"``). This subclass keeps the formatted string for display and
    compares the original float in ``__lt__`` so sorting is numeric. ``EditRole``
    stays a float so CSV export / inline edit see a number, not a string.
    """

    def __init__(self, value: float, display: str) -> None:
        super().__init__()
        self._value: float = float(value)
        self._display: str = display
        self.setData(Qt.ItemDataRole.EditRole, float(value))

    def data(self, role: int) -> object:
        if role == Qt.ItemDataRole.DisplayRole:
            return self._display
        return super().data(role)

    def __lt__(self, other: "QTableWidgetItem") -> bool:
        if isinstance(other, FormattedNumericItem):
            return self._value < other._value
        if isinstance(other, NoValueItem):
            # whatever this number is shown as: a text that starts with
            # a sign beyond the dash ("≥90") would lose to it as a string
            return not _sorted_downwards(self)
        # other is a plain QTableWidgetItem (e.g. a "—" dash cell). Do NOT call
        # super().__lt__() — on PySide6 that virtual call re-dispatches into this
        # Python override → infinite recursion. Compare against its numeric
        # EditRole if present, else fall back to a plain string compare.
        try:
            return self._value < float(other.data(Qt.ItemDataRole.EditRole))
        except (TypeError, ValueError):
            return self._display < (other.text() or "")

    def text(self) -> str:  # type: ignore[override]
        # Keep ``item.text()`` aligned with ``data(DisplayRole)`` so callers
        # (CSV export, copy-to-clipboard) see the formatted form.
        return self._display


class FreeTextLabel(QLabel):
    """A line of the user's text -- a name, an ID -- that takes the width it is
    given: it goes on to the next line, a word too long for one line as well.
    A plain label asks for the width of its text, and a name of forty signs
    pushed the window past the edge of the screen."""

    _SIGNS_WHOLE = 8            # a word is wrapped after so many signs

    def __init__(self, text: str = "", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setWordWrap(True)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setText(text)

    def setText(self, text: str) -> None:  # noqa: N802
        self.setToolTip("" if text == NO_VALUE else text)
        super().setText(" ".join(MAY_BREAK.join(
            word[at:at + self._SIGNS_WHOLE] for at in range(0, len(word), self._SIGNS_WHOLE))
            for word in text.split(" ")))

    def text(self) -> str:
        return super().text().replace(MAY_BREAK, "")


class OneLineLabel(QLabel):
    """A line in a row too narrow for some of what it has to say: what does not
    fit ends in an ellipsis. A plain label is cut through a letter there, and
    nothing tells that there is more of it, in the tooltip its owner gives it.
    ``text()`` is the whole of it."""

    def shown(self) -> str:
        """What of the text there is room for."""
        return self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, self.contentsRect().width())

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802
        QStylePainter(self).drawItemText(self.contentsRect(), self.alignment(), self.palette(), self.isEnabled(),
                                         self.shown(), self.foregroundRole())


class FilledFields:
    """The controls of a page that are filled from elsewhere — by the card of
    a tube. Filled anew, because what fills them has changed, they take what
    it has now, all but those the user has set otherwise since: what is on
    the page is not lost to an edit of a file."""

    # how a control of each kind is read and set
    _KINDS = (
        (QAbstractButton, "isChecked", "setChecked"),
        (QComboBox, "currentIndex", "setCurrentIndex"),
        (QDoubleSpinBox, "value", "setValue"),
        (QSpinBox, "value", "setValue"),
    )

    def __init__(self, page: QWidget) -> None:
        self._page = page
        self._put: Dict[QWidget, Optional[float]] = {}

    def _values(self) -> Dict[QWidget, float]:
        return {field: getattr(field, read)() for kind, read, _set in self._KINDS
                for field in self._page.findChildren(kind)}

    def note(self, but: Collection[QWidget] = ()) -> None:
        """The page has just been filled — all but the fields ``but``."""
        self._put = {field: self._put.get(field) if field in but else value
                     for field, value in self._values().items()}

    def note_of(self, fields: Iterable[QWidget]) -> None:
        """These fields of the page have just been filled, and no others."""
        now = self._values()
        self._put.update((field, now[field]) for field in fields)

    def anew(self, fill: Callable[[], None]) -> None:
        """Fill the page again (``fill`` ends with :meth:`note`), and put
        back what the user has set — but for a control ``fill`` has switched
        off: the second section of a tube whose card has one."""
        users = {field: value for field, value in self._values().items()
                 if value != self._put.get(field)}
        fill()
        for kind, _read, put in self._KINDS:
            for field, value in users.items():
                if isinstance(field, kind) and field.isEnabledTo(field.parentWidget()):
                    getattr(field, put)(value)


def make_double_spinbox(
    *,
    min_val: float,
    max_val: float,
    value: float,
    step: Optional[float] = None,
    decimals: Optional[int] = None,
    suffix: str = "",
    prefix: str = "",
    tooltip_key: Optional[str] = None,
    on_change: Optional[Callable[[float], None]] = None,
    fixed_width: Optional[int] = None,
    keyboard_tracking: bool = True,
) -> QDoubleSpinBox:
    """Build a configured ``NumberField``.

    Args:
        min_val, max_val: spinbox range (inclusive).
        value: initial value (Qt clamps to range automatically).
        step: ``setSingleStep`` — omitted when ``None``.
        decimals: ``setDecimals`` — omitted when ``None``. Applied BEFORE
            ``setRange`` (Qt rounds bounds to the current decimals).
        suffix: ``setSuffix`` (e.g. ``" V"`` / ``" kΩ"``).
        prefix: ``setPrefix`` (e.g. ``"Ub "`` / ``"Ra "``).
        tooltip_key: i18n key passed through ``t()``.
        on_change: optional ``valueChanged`` slot (``float``).
        fixed_width: pixel width applied via ``setFixedWidth``.
        keyboard_tracking: pass ``False`` for spinboxes whose ``on_change``
            commands hardware — with Qt's default tracking, typing "12.6"
            fires valueChanged for the intermediate 1 and 12 too.
    """
    sb = NumberField()
    # setDecimals FIRST. Qt rounds bounds to the CURRENT decimals
    # at setRange time; that Qt 6.10 RESTORES the full-precision bound
    # on a later setDecimals is not documented, and this order does not
    # depend on it.
    if decimals is not None:
        sb.setDecimals(decimals)
    sb.setRange(min_val, max_val)
    if step is not None:
        sb.setSingleStep(step)
    sb.setValue(value)
    if not keyboard_tracking:
        sb.setKeyboardTracking(False)
    if suffix:
        sb.setSuffix(suffix)
    if prefix:
        sb.setPrefix(prefix)
    if tooltip_key:
        sb.setToolTip(t(tooltip_key))
    if fixed_width is not None:
        sb.setFixedWidth(fixed_width)
    if on_change is not None:
        sb.valueChanged.connect(on_change)
    return sb


def make_int_spinbox(
    *,
    min_val: int,
    max_val: int,
    value: int,
    step: int = 1,
    suffix: str = "",
    tooltip_key: Optional[str] = None,
    on_change: Optional[Callable[[int], None]] = None,
    fixed_width: Optional[int] = None,
) -> QSpinBox:
    """Build a configured ``WholeNumberField``.

    Same parameter shape as ``make_double_spinbox`` minus ``decimals``.
    """
    sb = WholeNumberField()
    sb.setRange(min_val, max_val)
    sb.setSingleStep(step)
    sb.setValue(value)
    if suffix:
        sb.setSuffix(suffix)
    if tooltip_key:
        sb.setToolTip(t(tooltip_key))
    if fixed_width is not None:
        sb.setFixedWidth(fixed_width)
    if on_change is not None:
        sb.valueChanged.connect(on_change)
    return sb
