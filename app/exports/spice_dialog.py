"""What is asked before a model of a tube is written: which model, of which
series, and which schematics to go with it."""
from __future__ import annotations

from typing import Callable, Dict, List, Mapping, Optional

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QGroupBox,
    QLabel,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from app.stage_text import circuit_name
from app.widget_factory import make_double_spinbox, ok_and_cancel
from i18n_setup import t
from lm19.amplifier.constants import CIRCUIT_CF, CIRCUIT_PP, CIRCUIT_SE, CIRCUIT_SE_XFMR
from lm19.tube_model_base import MODEL_TYPE_DEMPWOLF, MODEL_TYPE_KOREN, MODEL_TYPE_REEFMAN

SPICE_MODEL_CHOICES = [
    (MODEL_TYPE_KOREN, "Koren"),
    (MODEL_TYPE_DEMPWOLF, "Dempwolf v2"),
    (MODEL_TYPE_REEFMAN, "Reefman (Derk/DerkE)"),
]

# ── module local constants ──
# The loads of a loudspeaker offered, ohms, and the one the list stands on.
_LOUDSPEAKERS_OHM = ("4", "8", "16")
_USUAL_LOUDSPEAKER_OHM = "8"


def _model_type_radios(layout: QVBoxLayout) -> List[QRadioButton]:
    """One radio button per SPICE model type, the first one checked."""
    radios: List[QRadioButton] = []
    for key, label in SPICE_MODEL_CHOICES:
        radio = QRadioButton(label)
        radio.setChecked(not radios)
        radio.setToolTip(t("model.Model_type_tip"))
        radio._model_key = key
        radios.append(radio)
        layout.addWidget(radio)
    return radios


def _offer_the_fitters(radios: List[QRadioButton], own_screen: bool,
                       any_fitter: bool = True) -> None:
    """The Reefman model is of a tube whose screen has a voltage of its own:
    for another (``own_screen`` False) it is greyed out and says why — asked
    for, it refused after the file had been named. ``any_fitter`` False — no
    model is fitted at all."""
    for radio in radios:
        takes_the_tube = own_screen or radio._model_key != MODEL_TYPE_REEFMAN
        radio.setEnabled(any_fitter and takes_the_tube)
        radio.setToolTip(t("model.Model_type_tip" if takes_the_tube
                           else "model.err_needs_a_screen"))
        if radio.isChecked() and not takes_the_tube:
            radios[0].setChecked(True)


def _checked_model_type(radios: List[QRadioButton]) -> str:
    for radio in radios:
        if radio.isChecked():
            return radio._model_key
    return MODEL_TYPE_KOREN


class SpiceModelDialog(QDialog):
    """The model type alone — for an export that fits several
    measurements in one go and has nothing else to ask. ``own_screen`` —
    some of them are of tubes whose screen had a voltage of its own."""

    def __init__(self, parent: Optional[QWidget] = None,
                 own_screen: bool = True) -> None:
        super().__init__(parent)
        self.setWindowTitle(t("msg.Spice_export"))
        layout = QVBoxLayout(self)
        group = QGroupBox(t("msg.Spice_select_model"))
        self._model_radios = _model_type_radios(QVBoxLayout(group))
        _offer_the_fitters(self._model_radios, own_screen)
        layout.addWidget(group)
        layout.addWidget(ok_and_cancel(self))

    @property
    def model_type(self) -> str:
        return _checked_model_type(self._model_radios)


def ask_spice_model(parent: Optional[QWidget],
                    own_screen: bool = True) -> Optional[str]:
    """The model type the user picked (:class:`SpiceModelDialog`); None —
    the dialog was dismissed."""
    dialog = SpiceModelDialog(parent, own_screen)
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None
    return dialog.model_type


class SpiceExportDialog(QDialog):
    """Dialog for SPICE export options: model selection + test schematic."""

    def __init__(self, parent: Optional[QWidget] = None,
                 series_labels: Optional[Dict[int, str]] = None,
                 loaded_models: Optional[Dict[int, str]] = None,
                 source_sid: Optional[int] = None,
                 tube_b_sid: Optional[int] = None,
                 circuit: str = CIRCUIT_SE,
                 own_screen: Callable[[int], bool] = lambda _sid: True,
                 fitted_to: Optional[Mapping[int, int]] = None) -> None:
        """``loaded_models``: sid → model_type of the already-fitted model
        that series would be written by — enables the "export loaded model"
        checkbox. ``source_sid`` — the source chosen to begin with (the
        series the amplifier panel analyses); ``tube_b_sid`` — the second
        tube the panel has chosen for a pair of two; ``circuit`` — the stage
        that stands on the panel. ``own_screen`` — whether the tube of a
        series was measured with its screen at a voltage of its own;
        ``fitted_to`` — for a model fitted to a series, that series: the two
        are one tube."""
        super().__init__(parent)
        self.setWindowTitle(t("msg.Spice_export"))
        self.setMinimumWidth(320)
        self._series_labels = series_labels or {}
        self._loaded_models = loaded_models or {}
        self._own_screen = own_screen
        self._fitted_to = fitted_to or {}

        layout = QVBoxLayout(self)
        layout.addWidget(self._build_model_group())
        self.cb_test_schematic = QCheckBox(t("msg.Spice_generate_test_asc"))
        self.cb_test_schematic.setChecked(True)
        self.cb_test_schematic.setToolTip(t("tip.Spice_test_asc"))
        layout.addWidget(self.cb_test_schematic)

        amp_group = QGroupBox(t("msg.Spice_amp_schematic"))
        amp_layout = QVBoxLayout(amp_group)
        self._build_circuit(amp_layout, circuit)
        amp_layout.addLayout(self._build_transformer_row())
        amp_layout.addLayout(self._build_source_row(source_sid, tube_b_sid))
        self._let_the_choices_follow()

        layout.addWidget(amp_group)
        layout.addWidget(ok_and_cancel(self))

    # ── the parts ──

    def _build_model_group(self) -> QGroupBox:
        model_group = QGroupBox(t("msg.Spice_select_model"))
        model_layout = QVBoxLayout(model_group)
        self._model_radios = _model_type_radios(model_layout)
        self.cb_use_loaded = QCheckBox(t("msg.Spice_use_loaded"))
        self.cb_use_loaded.setToolTip(t("tip.Spice_use_loaded"))
        self.cb_use_loaded.toggled.connect(self._on_use_loaded_toggled)
        model_layout.addWidget(self.cb_use_loaded)
        return model_group

    def _build_circuit(self, layout: QVBoxLayout, circuit: str) -> None:
        """Whether a schematic of a stage is wanted, and of which."""
        self.cb_amp_schematic = QCheckBox(t("msg.Spice_generate_amp_asc"))
        self.cb_amp_schematic.setChecked(False)
        self.cb_amp_schematic.setToolTip(t("tip.Spice_amp_asc"))
        layout.addWidget(self.cb_amp_schematic)

        self.amp_circuit_combo = QComboBox()
        for one in (CIRCUIT_SE, CIRCUIT_SE_XFMR, CIRCUIT_CF, CIRCUIT_PP):
            self.amp_circuit_combo.addItem(circuit_name(one, t), one)
        self.amp_circuit_combo.setToolTip(t("tip.Spice_amp_circuit"))
        self.amp_circuit_combo.setCurrentIndex(
            max(self.amp_circuit_combo.findData(circuit), 0))
        layout.addWidget(self.amp_circuit_combo)

    def _build_transformer_row(self) -> QFormLayout:
        """What the transformer of a stage is made for."""
        xfmr_row = QFormLayout()
        self._rload_label = QLabel(t("common.Label_colon", label=t("msg.Spice_r_load")))
        self.rload_combo = QComboBox()
        for ohm in _LOUDSPEAKERS_OHM:
            self.rload_combo.addItem(f"{ohm} Ω", ohm)
        self.rload_combo.setCurrentIndex(_LOUDSPEAKERS_OHM.index(_USUAL_LOUDSPEAKER_OHM))
        self.rload_combo.setToolTip(t("tip.Spice_rload"))
        xfmr_row.addRow(self._rload_label, self.rload_combo)

        self._flow_label = QLabel(t("common.Label_colon", label=t("msg.Spice_f_low")))
        self.flow_spin = make_double_spinbox(
            min_val=5.0, max_val=100.0, value=20.0,
            suffix=" Hz", tooltip_key="tip.Spice_flow",
        )
        xfmr_row.addRow(self._flow_label, self.flow_spin)

        self._xfmr_widgets = [self._rload_label, self.rload_combo,
                              self._flow_label, self.flow_spin]
        return xfmr_row

    def _build_source_row(self, source_sid: Optional[int],
                          tube_b_sid: Optional[int]) -> QFormLayout:
        """The series the tube is of and, for a pair of two, the second one.
        With one series there is nothing to choose: the list is hidden."""
        source_row = QFormLayout()
        self._source_label = QLabel(t("msg.Spice_source") + ":")
        self.pp_tube_a_combo = QComboBox()
        self.pp_tube_a_combo.setToolTip(t("tip.Spice_pp_tube_a"))
        for sid, label in self._series_labels.items():
            self.pp_tube_a_combo.addItem(label, sid)
        chosen = (self.pp_tube_a_combo.findData(source_sid)
                  if source_sid is not None else -1)
        if chosen >= 0:
            self.pp_tube_a_combo.setCurrentIndex(chosen)
        source_row.addRow(self._source_label, self.pp_tube_a_combo)

        self._pp_label_b = QLabel(t("common.Label_colon", label=t("amp.pp_tube_b")))
        self.pp_tube_b_combo = QComboBox()
        self.pp_tube_b_combo.setToolTip(t("tip.Spice_pp_tube_b"))
        self._fill_tube_b(tube_b_sid)
        source_row.addRow(self._pp_label_b, self.pp_tube_b_combo)

        self._source_widgets = [self._source_label, self.pp_tube_a_combo]
        self._pp_widgets = [self._pp_label_b, self.pp_tube_b_combo]
        if len(self._series_labels) <= 1:
            for w in self._source_widgets:
                w.setVisible(False)
        return source_row

    def _let_the_choices_follow(self) -> None:
        """What one choice leaves of the others, from the start on."""
        self.amp_circuit_combo.currentIndexChanged.connect(self._on_circuit_changed)
        self.pp_tube_a_combo.currentIndexChanged.connect(
            self._update_loaded_availability)
        self.pp_tube_a_combo.currentIndexChanged.connect(
            lambda _index: self._fill_tube_b(self.pp_tube_b_sid))
        self.pp_tube_b_combo.currentIndexChanged.connect(self._update_the_fitters)
        self._on_circuit_changed()
        self._update_loaded_availability()

    # ── what is chosen ──

    @property
    def model_type(self) -> str:
        return _checked_model_type(self._model_radios)

    @property
    def generate_test_schematic(self) -> bool:
        return self.cb_test_schematic.isChecked()

    @property
    def generate_amp_schematic(self) -> bool:
        return self.cb_amp_schematic.isChecked()

    @property
    def amp_circuit(self) -> str:
        return self.amp_circuit_combo.currentData() or CIRCUIT_SE

    @property
    def r_load(self) -> str:
        return self.rload_combo.currentData() or _USUAL_LOUDSPEAKER_OHM

    @property
    def f_low(self) -> float:
        return self.flow_spin.value()

    @property
    def pp_tube_a_sid(self) -> Optional[int]:
        return self.pp_tube_a_combo.currentData()

    @property
    def pp_tube_b_sid(self) -> Optional[int]:
        """None = matched pair (same as tube A)."""
        return self.pp_tube_b_combo.currentData()

    def source_sid(self) -> int:
        """Series id of the selected data source (0 = current scan)."""
        sid = self.pp_tube_a_combo.currentData()
        return 0 if sid is None else sid

    @property
    def use_loaded_model(self) -> bool:
        return self.cb_use_loaded.isChecked()

    # ── what one choice leaves of the others ──

    def _fill_tube_b(self, chosen: Optional[int]) -> None:
        """The second tubes a pair may have: every series but those of the
        source — a tube makes no pair with itself, nor with a model of
        itself — with ``chosen`` standing while it is one of them, else the
        matched pair."""
        combo = self.pp_tube_b_combo
        combo.clear()
        combo.addItem(t("msg.Spice_pp_matched"), None)
        source = self._fitted_to.get(self.pp_tube_a_sid, self.pp_tube_a_sid)
        for sid, label in self._series_labels.items():
            if self._fitted_to.get(sid, sid) != source:
                combo.addItem(label, sid)
        at = combo.findData(chosen) if chosen is not None else 0
        combo.setCurrentIndex(max(at, 0))

    def _update_loaded_availability(self) -> None:
        """The checkbox lives only where a fitted model actually exists
        for the selected source series. With exactly ONE model overall it
        stays reachable even when the source combo is hidden."""
        model_type = self._loaded_models.get(self.source_sid())
        if (model_type is None and len(self._loaded_models) == 1
                and len(self._series_labels) <= 1):
            # source combo hidden → no explicit choice was possible; the
            # single fitted model is unambiguous. With a visible combo a
            # modelless source keeps the checkbox off (no silent swap).
            model_type = next(iter(self._loaded_models.values()))
        self.cb_use_loaded.setEnabled(model_type is not None)
        if model_type is None:
            self.cb_use_loaded.setChecked(False)
        self._update_the_fitters()

    def _on_use_loaded_toggled(self, _checked: bool) -> None:
        # exporting as-is → the fitter choice is moot; grey it out
        self._update_the_fitters()

    def _update_the_fitters(self, *_args: object) -> None:
        """The fitters that take the tubes chosen: the source and, of a pair
        of two, the second one."""
        second = self.pp_tube_b_sid if self.amp_circuit == CIRCUIT_PP else None
        chosen = [self.source_sid()] + ([] if second is None else [second])
        _offer_the_fitters(self._model_radios,
                           all(self._own_screen(sid) for sid in chosen),
                           any_fitter=not self.use_loaded_model)

    def _on_circuit_changed(self) -> None:
        circuit = self.amp_circuit_combo.currentData()
        is_pp = circuit == CIRCUIT_PP
        has_xfmr = circuit in (CIRCUIT_SE_XFMR, CIRCUIT_PP)
        for w in self._pp_widgets:
            w.setVisible(is_pp)
        for w in self._xfmr_widgets:
            w.setVisible(has_xfmr)
        self._update_the_fitters()
        # of a pair it is the source of the first tube
        self._source_label.setText(t("common.Label_colon", label=t(
            "msg.Spice_tube_a" if is_pp else "msg.Spice_source")))
