from typing import Dict, List, Optional, Tuple

from lm19.calibration import CHANNEL_IH, CHANNEL_UH, CalibrationData
from lm19.protocol import PARAM_IH, PARAM_UH, LM19Serial, decode_ih, decode_uh

from PySide6.QtCore import QDate, QLocale, QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDateEdit,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from app.tube_browser import load_reference_data
from app.tube_picker import TubeSelectorCombo
from app.ui_theme import (
    COLOR_LIGHT_BLUE, MARGIN, SPACING_NORMAL, socket_label_font, text_color_style,
)
from i18n_setup import t
from lm19.config import LampConfig
from lm19.constants import EPS, HEATER_NEAR_ZERO_A, HEATER_NEAR_ZERO_V, MW_PER_W
from lm19.label_formats import NO_VALUE

# What a measurement of a lamp nobody has named is filed under, once that is
# agreed to: the ID every box of tubes begins with.
DEFAULT_LAMP_ID = "L1"

# ── module local constants ──
_MFG_DATE_MIN_YEAR = 1900
_MFG_JSON_FORMAT = "yyyy-MM"  # ISO-like, lexicographically sortable; shown so too


def lamp_by_now(measured_on: Tuple[str, str], now: Tuple[str, str]) -> Tuple[str, str]:
    """The lamp, its type and ID, something was measured on, with the lamp *now*
    on the panel. One that had no ID then ("") has been named since if the panel
    still stands at its type; of another type it is what it is filed under."""
    tube, lamp_id = measured_on
    if lamp_id:
        return measured_on
    return now if tube == now[0] else (tube, DEFAULT_LAMP_ID)


class LampPanel(QGroupBox):
    """Reusable lamp-selection panel used by Measure and Health tabs."""

    tube_changed = Signal(str)
    lamp_id_changed = Signal(str)
    anode_changed = Signal(int)

    def __init__(
        self,
        *,
        name_label: str = "",
        show_name: bool = True,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(t("lamp.Lamp"), parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(MARGIN, MARGIN, MARGIN, MARGIN)
        outer.setSpacing(SPACING_NORMAL)
        # The operating-point line spans the full width UNDER this row, so
        # it starts at the socket letter instead of being indented into the
        # form column — the widest single string in the panel gets the
        # widest slot available to it.
        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(SPACING_NORMAL)

        self.socket_label = QLabel("")
        self.socket_label.setFont(socket_label_font())
        self.socket_label.setFixedWidth(44)
        self.socket_label.setAlignment(Qt.AlignCenter | Qt.AlignVCenter)
        self.socket_label.setStyleSheet(text_color_style(COLOR_LIGHT_BLUE))
        self.socket_label.setToolTip(t("tip.Socket_type"))
        top_row.addWidget(self.socket_label)

        form = QFormLayout()

        # a combo whose list is the tube reference window
        self.tube_combo = TubeSelectorCombo()
        self.tube_combo.setToolTip(t("tip.Lamp_type"))
        self.lamp_id_edit = QLineEdit()
        self.lamp_id_edit.setToolTip(t("tip.Lamp_ID"))

        type_id_row = QHBoxLayout()
        type_id_row.addWidget(QLabel(t("lamp.Type")))
        type_id_row.addWidget(self.tube_combo)
        type_id_row.addWidget(QLabel(t("lamp.Lamp_ID")))
        type_id_row.addWidget(self.lamp_id_edit, 1)
        form.addRow(type_id_row)

        self.anode_group = QButtonGroup(self)
        self.anode_1 = QRadioButton("1")
        self.anode_2 = QRadioButton("2")
        self.anode_1.setChecked(True)
        self.anode_group.addButton(self.anode_1, 1)
        self.anode_group.addButton(self.anode_2, 2)
        self.anode_1.setToolTip(t("tip.Anode_select"))
        self.anode_2.setToolTip(t("tip.Anode_select"))
        anode_row = QHBoxLayout()
        anode_row.addWidget(self.anode_1)
        anode_row.addWidget(self.anode_2)
        anode_row.addStretch(1)
        self._row_of_the_section = anode_row
        form.addRow(t("lamp.Anode"), anode_row)

        self.name_edit = QLineEdit("")
        self.name_edit.setToolTip(t("tip.Measurement_name"))
        if show_name:
            form.addRow(name_label or t("lamp.Measurement_name"), self.name_edit)

        self.mfg_date_cb = QCheckBox(t("lamp.Mfg_date"))
        self.mfg_date_cb.setToolTip(t("tip.Mfg_date"))
        self.mfg_date_edit = QDateEdit()
        self.mfg_date_edit.setDisplayFormat(_MFG_JSON_FORMAT)
        self.mfg_date_edit.setCalendarPopup(True)
        # (the months of its calendar are words, and those of the user's Windows)
        self.mfg_date_edit.setLocale(QLocale.system())
        self.mfg_date_edit.setMinimumDate(QDate(_MFG_DATE_MIN_YEAR, 1, 1))
        self.mfg_date_edit.setMaximumDate(QDate.currentDate())
        self.mfg_date_edit.setDate(QDate.currentDate())
        self.mfg_date_edit.setEnabled(False)
        self.mfg_date_edit.setToolTip(t("tip.Mfg_date"))
        mfg_row = QHBoxLayout()
        mfg_row.addWidget(self.mfg_date_cb)
        mfg_row.addWidget(self.mfg_date_edit, 1)
        form.addRow(mfg_row)

        # The date last entered for each lamp, by its type and ID (in memory,
        # for the session): two types have an "L1" each
        self._mfg_registry: Dict[Tuple[str, str], str] = {}
        # the type the date that stands in the field is of
        self._tube_of_the_date = ""
        # the tube that stood chosen when it left the list, and the one that
        # stands there for it
        self._gone_from_the_list: Tuple[str, str] = ("", "")

        top_row.addLayout(form, 1)
        outer.addLayout(top_row)

        self.mode_label = QLabel(t("lamp.Mode"))
        outer.addWidget(self.mode_label)

        self.tube_combo.currentTextChanged.connect(self.tube_changed.emit)
        self.lamp_id_edit.textChanged.connect(self._on_lamp_id_changed)
        self.anode_group.idClicked.connect(self.anode_changed.emit)
        self.mfg_date_cb.toggled.connect(self._on_mfg_toggled)
        self.mfg_date_edit.dateChanged.connect(self._on_mfg_date_changed)

    # --- Public API ---

    def put_beside_the_section(self, widget: QWidget) -> None:
        """What the tab of the panel has to add, at the end of its shortest row."""
        self._row_of_the_section.addWidget(widget)

    def set_lamps(self, lamps: List[LampConfig], current: str = "") -> str:
        """Put these tubes into the list; the one chosen (``current``) stays
        so. One that is in the list no more — returned, "" for none — gives
        its place to the first, and takes it back when a later list has it,
        unless another has been chosen meanwhile."""
        gone, stand_in = self._gone_from_the_list
        wanted = gone if gone and current == stand_in else current
        # the window that opens for the list has the cards of the list, and
        # not whatever the file holds by then
        self.tube_combo.set_data_loader(lambda: load_reference_data(lamps))
        with QSignalBlocker(self.tube_combo):
            self.tube_combo.clear()
            self.tube_combo.addItems([lamp.tube_type for lamp in lamps])
            places = map(self.tube_combo.findText, (wanted, current))
            self.tube_combo.setCurrentIndex(next((place for place in places if place >= 0), 0))
        now = self.tube_combo.currentText()
        self._gone_from_the_list = ("", "") if now == wanted else (wanted, now)
        return "" if now in (wanted, current) else wanted

    def apply_lamp(self, lamp: LampConfig) -> None:
        if lamp.tube_type != self._tube_of_the_date:
            # (a card read anew is of the same lamp: what the user has made
            # of its date stands)
            self._tube_of_the_date = lamp.tube_type
            self._propose_the_date()
        self.socket_label.setText(lamp.socket if lamp.socket else NO_VALUE)

        self.anode_2.setEnabled(lamp.anodes >= 2)
        (self.anode_2 if lamp.measuring_anode == 2 else self.anode_1).setChecked(True)

        pa = (lamp.ua * lamp.ia) / MW_PER_W
        # (a card gives one of the two: "Ih 0.0 A" reads as a heater that is off)
        heater = (t("compare.Heater_Ih", value=f"{lamp.ih:g}") if lamp.heated_by_current
                  else t("compare.Heater_Uh", value=f"{lamp.uh:g}"))
        # User-facing string — via t(), not hardcoded English.
        if lamp.is_triode:
            self.mode_label.setText(
                t("lamp.Mode_line_triode", heater=heater,
                  ua=f"{lamp.ua:.0f}", ia=f"{lamp.ia:.3g}",
                  ug1=f"{lamp.ug1:.3g}", pa=f"{pa:.2f}")
            )
        else:
            pg2 = (lamp.ug2 * lamp.ig2) / MW_PER_W
            self.mode_label.setText(
                t("lamp.Mode_line_pentode", heater=heater,
                  ua=f"{lamp.ua:.0f}", ia=f"{lamp.ia:.3g}",
                  ug1=f"{lamp.ug1:.3g}", ug2=f"{lamp.ug2:.0f}",
                  pa=f"{pa:.2f}", pg2=f"{pg2:.2f}")
            )

    def tube_type(self) -> str:
        return self.tube_combo.currentText().strip()

    def typed_id(self) -> str:
        """The ID somebody has given the lamp; "" - nobody has."""
        return self.lamp_id_edit.text().strip()

    def lamp_id(self) -> str:
        """... and what it is filed under."""
        return self.typed_id() or DEFAULT_LAMP_ID

    def may_be_filed(self, title: str, question: str) -> bool:
        """Whether what is measured may be filed under the ID that stands
        here. An empty field stands for the ID every box of tubes begins with:
        a tube nobody had named went into the history of L1, was compared with
        its baseline, and paired in its place. *question* names what it would
        be filed as."""
        if self.typed_id():
            return True
        if QMessageBox.question(self, title, question, QMessageBox.Yes | QMessageBox.No,
                                QMessageBox.No) != QMessageBox.Yes:
            self.lamp_id_edit.setFocus()
            return False
        self.lamp_id_edit.setText(self.lamp_id())
        return True

    def name(self) -> str:
        return self.name_edit.text().strip()

    def anode(self) -> int:
        return self.anode_group.checkedId()

    def mfg_date(self) -> str:
        """Return manufacturing date as ``YYYY-MM`` string, or ``""`` if not set."""
        if not self.mfg_date_cb.isChecked():
            return ""
        return self.mfg_date_edit.date().toString(_MFG_JSON_FORMAT)

    def set_mfg_date(self, value: str) -> None:
        """Set manufacturing date from ``YYYY-MM`` string. Empty string clears.

        Programmatic setter: signals are blocked to avoid spurious change
        emissions, but the registry is updated explicitly so a lamp dated via
        this path is remembered the same as one dated via the UI.
        """
        if not value:
            with QSignalBlocker(self.mfg_date_cb):
                self.mfg_date_cb.setChecked(False)
                self.mfg_date_edit.setEnabled(False)
            return
        d = QDate.fromString(value, _MFG_JSON_FORMAT)
        if not d.isValid():
            return
        with QSignalBlocker(self.mfg_date_cb), QSignalBlocker(self.mfg_date_edit):
            self.mfg_date_cb.setChecked(True)
            self.mfg_date_edit.setEnabled(True)
            self.mfg_date_edit.setDate(d)
        self._remember_current_mfg()

    def _on_lamp_id_changed(self, text: str) -> None:
        self.lamp_id_changed.emit(text)
        self._propose_the_date()

    def _lamp_of_the_date(self) -> Optional[Tuple[str, str]]:
        """The lamp a date typed now is of; ``None`` while the ID is empty.
        The raw ID, not the one the program puts in the place of none: a date
        kept under that would never be proposed again."""
        lamp_id = self.typed_id()
        return (self.tube_type(), lamp_id) if lamp_id else None

    def _propose_the_date(self) -> None:
        """The date entered before for the lamp that stands here now, or none:
        one filled in at a keystroke on the way ("L1" while "L10" is typed) or
        left by another tube is not of this lamp, and it goes into its record."""
        self.set_mfg_date(self._mfg_registry.get(self._lamp_of_the_date() or ("", ""), ""))

    def _on_mfg_toggled(self, checked: bool) -> None:
        self.mfg_date_edit.setEnabled(checked)
        if checked:
            self._remember_current_mfg()

    def _on_mfg_date_changed(self, _date: QDate) -> None:
        if self.mfg_date_cb.isChecked():
            self._remember_current_mfg()

    def _remember_current_mfg(self) -> None:
        value, lamp = self.mfg_date(), self._lamp_of_the_date()
        if value and lamp:
            self._mfg_registry[lamp] = value


def read_heater_level(
    client: LM19Serial,
    use_uh: bool,
    calibration: Optional[CalibrationData] = None,
) -> float:
    """Read the live heater value on one channel — V when *use_uh*, else A.

    *calibration* converts the device reading into the physical domain;
    ``None`` keeps the raw decode.

    For the thread of the window, like the other questions here: it hears no
    button until the answer has come (``LM19Serial.reads_first``).
    """
    name, channel, decode = (PARAM_UH, CHANNEL_UH, decode_uh) if use_uh else (PARAM_IH, CHANNEL_IH, decode_ih)
    with client.reads_first():
        now = decode(client.get_param(name, real=True))
    return calibration.apply_read(channel, now) if calibration else now


def heater_is_on(level: float, by_voltage: bool) -> bool:
    """Whether a heater read at *level* (V or A of its channel) is heated
    at all."""
    return level >= (HEATER_NEAR_ZERO_V if by_voltage else HEATER_NEAR_ZERO_A)


def check_heater_level(
    client: LM19Serial,
    lamp: LampConfig,
    ratio: float,
    calibration: Optional[CalibrationData] = None,
) -> Tuple[float, float, str]:
    """Read current heater level and return (now_value, required_value, unit).

    Uses Uh (V) for voltage-heated lamps, Ih (A) for current-heated. The
    required value is the lamp nominal scaled by *ratio*.
    """
    use_uh = lamp.uh > 0
    now = read_heater_level(client, use_uh, calibration)
    nominal = lamp.uh if use_uh else lamp.ih
    return now, nominal * ratio, "V" if use_uh else "A"


def heater_of_another_tube(
    client: LM19Serial,
    lamp: LampConfig,
    calibration: Optional[CalibrationData] = None,
    *,
    least: float = 0.0,
) -> Optional[Tuple[float, float]]:
    """Uh (V) and Ih (A) the heater stands at when they are not of this
    tube: above the most its card allows, on but below *least* (V or A of
    its channel), or held by the channel it does not use. ``None`` — the
    heater is its own, or off.

    Every run leaves the heater on, and the selector alone tells the
    program of another tube: an EL84 put in after an ECC83 stands at the
    12.6 V of the ECC83 until somebody looks, and an ECC83 after an EL84 at
    half of what it needs."""
    by_voltage = lamp.uh > 0
    uh = read_heater_level(client, True, calibration)
    ih = read_heater_level(client, False, calibration)
    own, most = ((uh, lamp.limits["uh_max"]) if by_voltage
                 else (ih, lamp.limits["ih_max"]))
    cold = heater_is_on(own, by_voltage) and own < least
    with client.reads_first():
        other_channel = client.get_param(PARAM_IH if by_voltage else PARAM_UH, real=False) > 0
    return (uh, ih) if own > most or cold or other_channel else None


def heater_is_told(client: LM19Serial, by_voltage: bool, level: float,
                   calibration: Optional[CalibrationData] = None) -> bool:
    """Whether the tester was told a heater of at least *level*, V or A: one
    that reads less is on its way there, and a run waits for it."""
    name, channel, decode = (PARAM_UH, CHANNEL_UH, decode_uh) if by_voltage else (PARAM_IH, CHANNEL_IH, decode_ih)
    with client.reads_first():
        held = decode(client.get_param(name, real=False))
    return held + EPS >= (calibration.apply_set(channel, level) if calibration else level)


def nothing_flows_text(client: LM19Serial, calibration: Optional[CalibrationData] = None) -> str:
    """What to ask of a heater with a voltage on it that draws no current; "" -
    it does, or stands at nothing. A tube heated from elsewhere looks like one
    whose thread is broken: the setpoint of the tube before is left on the
    terminals."""
    uh = read_heater_level(client, True, calibration)
    if not heater_is_on(uh, True) or heater_is_on(read_heater_level(client, False, calibration), False):
        return ""
    return t("msg.Heater_from_elsewhere", uh=f"{uh:.2f}")


def unfinished_warm_up_text(
    client: LM19Serial,
    lamp: LampConfig,
    calibration: Optional[CalibrationData] = None,
) -> str:
    """What the user is told of a heater the tube has not had its warm-up on
    yet; "" — it is off, which every run tells in its own words."""
    uh = read_heater_level(client, True, calibration)
    ih = read_heater_level(client, False, calibration)
    by_voltage = lamp.uh > 0
    if not heater_is_on(uh if by_voltage else ih, by_voltage):
        return ""
    return t("msg.Warm_up_unfinished", uh=f"{uh:.2f}", ih=f"{ih:.2f}",
             tube=lamp.tube_type)


def heater_of_another_tube_text(lamp: LampConfig, stands: Tuple[float, float]) -> str:
    """What the user is told of such a heater."""
    uh, ih = stands
    needs = (f"{lamp.uh:.2f} {t('common.V')}" if lamp.uh > 0
             else f"{lamp.ih:.2f} {t('common.A')}")
    return t("msg.Heater_of_another_tube", uh=f"{uh:.2f}", ih=f"{ih:.2f}",
             tube=lamp.tube_type, needs=needs)
