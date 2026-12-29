"""Amplifier control panel — left-panel widget for amplifier analysis.

Contains collapsible sections: Circuit, Source & Data, Parameters,
Optimizer, and Results. Emits settings_changed when any control changes.
Provides params_snapshot() to read all settings as AmpParams,
and show_results() to display analysis results.

What has a logic of its own stands in a module of its own: the windings of the
output transformer with the load they are read with (``amp_winding_fields``),
the sweeps of them (``amp_winding_sweeps``), the optimizer
(``amp_optimizer_section``).
"""

from __future__ import annotations

import logging
import math
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Mapping, Optional, Tuple

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from app.amp_optimizer_section import OptimizerSection
from app.amp_winding_fields import WindingFields
from app.amp_winding_sweeps import WindingSweeps
from app.checkable_combo import CheckableComboBox
from app.collapsible import CollapsibleGroup
from app.series_choice import StandsOnTheScan
from app.ui_theme import STYLE_MUTED_ITALIC, STYLE_RESULTS_LABEL
from app.widget_factory import make_double_spinbox
from i18n_setup import t
from lm19.amp_engine import AmpParams, SOURCE_MEASUREMENTS
from lm19.app_config import AppConfig
from lm19.config import LampConfig
from lm19.amplifier import SCREEN_RESISTOR_CIRCUITS
from lm19.amplifier.constants import (
    NFB_CIRCUITS,
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    HD_METHOD_5POINT,
    HD_METHOD_AUTO,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
)
from lm19.constants import PERCENT
from lm19.stage_fields import StageFields

if TYPE_CHECKING:
    from lm19.optimizer import OptimizerConstraints, OptPoint

log = logging.getLogger(__name__)


# ── module local constants ──
# Circuits whose load is entered in fields of their own: the anode load
# field of a single tube does not act in them.
_OWN_LOAD_CIRCUITS = frozenset({CIRCUIT_PP, CIRCUIT_CF})
# The screen levels the panel is set to are named to a volt.
_SCREEN_LEVEL_DECIMALS = 0
# Optimizer Ra grid derived from the CURRENT Ra spin: fixed lower
# bound; upper = Ra × span factor with a floor so a small Ra still gets a
# meaningful sweep. kΩ.
_OPT_RA_MIN_KOHM = 0.5
_OPT_RA_SPAN_FACTOR = 5.0
_OPT_RA_MAX_FLOOR_KOHM = 50.0
RESULTS_MIN_HEIGHT = 180  # minimum height for results scroll area
# Stages the "Optimize Ra" tool has no sweep for, each with the tooltip
# that says why and what to use instead. The tool sweeps the anode load
# of ONE tube: a follower has no anode load, and the load of a pair is
# another field, of another stage.
OPT_RA_UNAVAILABLE_TIPS = {
    CIRCUIT_CF: "amp.opt_ra_tip_follower",
    CIRCUIT_PP: "amp.opt_ra_tip_pair",
}
# Largest drive half-swing the field takes. A plain stage needs a few
# volts or tens of volts; with a cathode winding the grid has to be
# driven against the cathode swing as well (hundreds of volts for unity
# coupling).
SWING_MAX_V = 500.0
# Screen resistor: from a stopper of a hundred ohms to the megohms
# of a voltage amplifier's dropping resistor; its supply.
_SCREEN_RESISTOR_MAX_KOHM = 5000.0
_SCREEN_SUPPLY_MAX_V = 1000.0
# Room a spin box needs beyond its size hint to show the text it puts in
# place of zero whole (measured in the widget's own font).
_SPECIAL_TEXT_SLACK = "00"
# What binary fractions add to half of the last digit of a field.
_ROUNDING_SLACK = 1e-9
# What a line of the list of second tubes keeps beside its number: what its
# series holds, for the number may be given to another one.
_CONTENTS_ROLE = Qt.ItemDataRole.UserRole + 1


def _stands_at(field: QDoubleSpinBox, value: float) -> bool:
    """Whether a field stands at ``value``, as closely as it keeps one."""
    return (abs(field.value() - value)
            <= 0.5 * 10.0 ** -field.decimals() + _ROUNDING_SLACK)


# ═══════════════════════════════════════════════════════════════════════════
#  AmpControlPanel
# ═══════════════════════════════════════════════════════════════════════════


class AmpControlPanel(QWidget):
    """Left-panel control widget for amplifier analysis.

    Sections:
      1. Circuit — topology + circuit-specific controls
      2. Source & Data — series selector, data source multi-select, HD method
      3. Parameters — Ub, Ra, Ug1, Swing, PaMax, NFB + AutoQ/OptRa
      4. Optimizer — multi-parameter optimization (collapsed by default)
      5. Results — scrollable RichText label
    """

    settings_changed = Signal()       # any parameter of the stage
    source_chosen = Signal(int)       # another series is analysed: its id
    auto_q_requested = Signal()
    ra_optimize_requested = Signal()
    export_pdf_requested = Signal()   # export the analysis as a PDF report
    verify_requested = Signal()       # run LTspice verification
    verify_cancel_requested = Signal()  # cancel a running verification

    def __init__(self, parent: Optional[QWidget] = None, *,
                 app_config: Optional[AppConfig] = None) -> None:
        super().__init__(parent)
        self._block_signals = False
        # the series analysed: whether it goes back to the scan
        self._source_of_the_scan = StandsOnTheScan()
        # the config the tools of the window read: a tooltip that quotes
        # a figure of it quotes the one in force
        self._app_config = app_config or AppConfig()
        # what the card of the tube analysed allows its screen (W) and its
        # anode (V); 0 - it says nothing
        self._pg2_max_w = 0.0
        self._ua_max_v = 0.0
        # whether that tube has a screen, and the tooltips the settings of a
        # screen carry for one that has (see set_stage_has_screen)
        self._stage_has_screen = True
        self._screen_tips: Dict[QWidget, str] = {}
        # the series on the plots by their names, and what each holds
        self._series: Dict[int, str] = {}
        self._series_contents: Mapping[int, object] = {}
        self._fitted_to: Mapping[int, int] = {}
        self._build_ui()

    def _opt_ra_tip(self) -> str:
        """The tooltip of "optimize Ra": the span of its sweep is a
        matter of the config."""
        config = self._app_config
        # (as the sweep takes them, whichever key holds the lower end)
        low, high = sorted((config.amp_opt_ra_min_factor, config.amp_opt_ra_max_factor))
        lowest, highest = sorted((config.amp_opt_ra_min_abs_kohm, config.amp_opt_ra_max_abs_kohm))
        return t("amp.opt_ra_tip", low=f"{low * PERCENT:g}", high=f"{high * PERCENT:g}",
                 min=f"{lowest:g}", max=f"{highest:g}")

    def _sweeps(self) -> Dict[str, Any]:
        """The sweeps of the plots of the amplifier tab as the config
        sets them: the points of the swing sweep, the range and the points
        of the load sweep. The stage carries them to the engine."""
        config = self._app_config
        return dict(
            amp_steps=config.amp_sweep_amplitude_steps,
            ra_steps=config.amp_sweep_ra_steps,
            ra_min_factor=config.amp_sweep_ra_min_factor,
            ra_max_factor=config.amp_sweep_ra_max_factor,
            ra_min_abs=config.amp_sweep_ra_min_abs_kohm,
            ra_max_abs=config.amp_sweep_ra_max_abs_kohm)

    # ── Build UI ──────────────────────────────────────────────────

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(2, 2, 2, 2)
        root.setSpacing(4)

        self._create_the_load_fields()
        root.addWidget(self._build_circuit_section())
        root.addWidget(self._build_source_section())
        root.addWidget(self._build_params_section())
        self.optimizer = OptimizerSection()
        root.addWidget(self.optimizer)
        root.addWidget(self._build_results_section())
        root.addStretch(1)
        # the choice of the circuit governs fields of every section: put
        # them in the state of the one the panel starts with
        self._update_circuit_widgets()

    def _create_the_load_fields(self) -> None:
        """The load of a stage is entered in a field of its circuit. They
        stand in two sections, and the windings are read with any of them."""
        self.ra_spin = make_double_spinbox(
            min_val=0.1, max_val=999.0, value=5.0,
            step=0.5, suffix=" kΩ",
            tooltip_key="amp.ra_tip",
            on_change=self._on_load_changed,
        )
        self.pp_raa_spin = make_double_spinbox(
            min_val=0.5, max_val=100.0, value=8.0,
            step=0.5, suffix=" kΩ",
            tooltip_key="amp.pp_raa_tip",
            on_change=self._on_load_changed,
        )
        # the load a follower is given and optimized over
        self.cf_rl_spin = make_double_spinbox(
            min_val=0.0, max_val=200.0, value=10.0,     # 0 - no load outside
            step=1.0, suffix=" kΩ",
            tooltip_key="amp.cf_rl_tip",
            on_change=self._on_setting_changed,
        )
        self.windings = WindingFields(
            {CIRCUIT_SE: self.ra_spin, CIRCUIT_SE_XFMR: self.ra_spin,
             CIRCUIT_PP: self.pp_raa_spin, CIRCUIT_CF: self.cf_rl_spin},
            on_change=self._on_setting_changed, as_one_change=self._as_one_change)

    @property
    def circuit(self) -> str:
        """The circuit of the stage."""
        return self.circuit_combo.currentData() or CIRCUIT_SE

    # ── Section 1: Circuit ────────────────────────────────────────

    def _build_circuit_section(self) -> QGroupBox:
        gb = CollapsibleGroup(t("amp.section_circuit"))
        gb.setToolTip(t("amp.section_circuit_tip"))
        layout = QVBoxLayout(gb)
        layout.setSpacing(4)

        self.circuit_combo = QComboBox()
        self.circuit_combo.addItem(t("amp.circuit_se"), CIRCUIT_SE)
        self.circuit_combo.addItem(t("amp.circuit_se_xfmr"), CIRCUIT_SE_XFMR)
        self.circuit_combo.addItem(t("amp.circuit_cf"), CIRCUIT_CF)
        self.circuit_combo.addItem(t("amp.circuit_pp"), CIRCUIT_PP)
        self.circuit_combo.setToolTip(t("amp.circuit_type_tip"))
        self.circuit_combo.currentIndexChanged.connect(self._on_circuit_changed)
        layout.addWidget(self.circuit_combo)

        # SE Transformer: Ra DC
        self._xfmr_widget = QWidget()
        xfmr_lay = QFormLayout(self._xfmr_widget)
        xfmr_lay.setContentsMargins(0, 0, 0, 0)
        self.xfmr_ra_dc_spin = make_double_spinbox(
            min_val=0.0, max_val=5.0, value=0.05,
            step=0.01, decimals=3, suffix=" kΩ",
            tooltip_key="amp.ra_dc_tip",
            on_change=self._on_setting_changed,
        )
        xfmr_lay.addRow(t("amp.ra_dc"), self.xfmr_ra_dc_spin)
        layout.addWidget(self._xfmr_widget)

        # CF: Rk, Rl
        self._cf_widget = QWidget()
        cf_lay = QFormLayout(self._cf_widget)
        cf_lay.setContentsMargins(0, 0, 0, 0)
        self.cf_rk_spin = make_double_spinbox(
            min_val=0.1, max_val=200.0, value=10.0,
            step=1.0, suffix=" kΩ",
            tooltip_key="amp.cf_rk_tip",
            on_change=self._on_setting_changed,
        )
        cf_lay.addRow(t("amp.rk"), self.cf_rk_spin)
        cf_lay.addRow(t("amp.rl"), self.cf_rl_spin)
        layout.addWidget(self._cf_widget)

        # PP: Raa and the resistance of a primary half
        self._pp_widget = QWidget()
        pp_form = QFormLayout(self._pp_widget)
        pp_form.setContentsMargins(0, 0, 0, 0)
        pp_form.addRow(t("amp.ra_aa"), self.pp_raa_spin)

        # PP transformer half-primary winding DC resistance (each half).
        # Influences DC Q-point: Ua_q ≈ Ub − Iq · ra_dc.
        self.pp_ra_dc_spin = make_double_spinbox(
            min_val=0.0, max_val=5.0, value=0.1,
            step=0.01, decimals=3, suffix=" kΩ",
            tooltip_key="amp.pp_ra_dc_tip",
            on_change=self._on_setting_changed,
        )
        pp_form.addRow(t("amp.pp_ra_dc"), self.pp_ra_dc_spin)

        layout.addWidget(self._pp_widget)

        # Windings of the output transformer: the two circuits that have
        # one share these rows.
        layout.addWidget(self.windings)

        # Resistor in series with the screen: every circuit but the
        # cathode follower.
        layout.addWidget(self._build_screen_widget())

        # PP: tap sweep of the optimizer, matched pair, tube B
        self._pp_tail_widget = QWidget()
        pp_lay = QVBoxLayout(self._pp_tail_widget)
        pp_lay.setContentsMargins(0, 0, 0, 0)
        pp_lay.setSpacing(4)
        # (of the optimizer: the stage has nothing of theirs)
        self.sweeps = WindingSweeps(lambda *_value: self.optimizer.optimizer_ranges_changed.emit())
        pp_lay.addLayout(self.sweeps)

        self.pp_matched_check = QCheckBox(t("amp.pp_matched"))
        self.pp_matched_check.setChecked(True)
        self.pp_matched_check.setToolTip(t("amp.pp_matched_tip"))
        self.pp_matched_check.toggled.connect(self._on_pp_matched_toggled)
        pp_lay.addWidget(self.pp_matched_check)

        self._pp_tube_b_label = QLabel(t("amp.pp_tube_b") + ":")
        pp_lay.addWidget(self._pp_tube_b_label)
        self.pp_tube_b_combo = QComboBox()
        self.pp_tube_b_combo.setPlaceholderText(t("amp.pp_tube_b_not_chosen"))
        self.pp_tube_b_combo.setToolTip(t("amp.pp_tube_b_tip"))
        self.pp_tube_b_combo.currentIndexChanged.connect(self._on_setting_changed)
        pp_lay.addWidget(self.pp_tube_b_combo)
        self._pp_tube_b_label.setVisible(False)
        self.pp_tube_b_combo.setVisible(False)

        layout.addWidget(self._pp_tail_widget)
        return gb

    def _build_screen_widget(self) -> QWidget:
        """Resistor in series with the screen: what it is, what feeds
        it, whether a capacitor stands across it."""
        self._screen_widget = QWidget()
        form = QFormLayout(self._screen_widget)
        form.setContentsMargins(0, 0, 0, 0)

        self.screen_resistor_spin = make_double_spinbox(
            min_val=0.0, max_val=_SCREEN_RESISTOR_MAX_KOHM, value=0.0,
            step=0.1, decimals=2, suffix=" kΩ",
            tooltip_key="amp.screen_resistor_tip",
            on_change=self._on_screen_feed_changed,
        )
        self.screen_resistor_spin.setSpecialValueText(
            t("amp.screen_resistor_none"))
        form.addRow(t("amp.screen_resistor"), self.screen_resistor_spin)

        self.screen_supply_spin = make_double_spinbox(
            min_val=0.0, max_val=_SCREEN_SUPPLY_MAX_V, value=0.0,
            step=10.0, decimals=0, suffix=" V",
            tooltip_key="amp.screen_supply_tip",
            on_change=self._on_setting_changed,
        )
        self.screen_supply_spin.setSpecialValueText(
            t("amp.screen_supply_anode"))
        # Qt sizes a spin box for its numbers and gives the text shown
        # in place of zero no room for the margins of the edit field
        self.screen_supply_spin.setMinimumWidth(
            self.screen_supply_spin.sizeHint().width()
            + self.screen_supply_spin.fontMetrics().horizontalAdvance(
                _SPECIAL_TEXT_SLACK))
        self.screen_bypass_cb = QCheckBox(t("amp.screen_bypass"))
        self.screen_bypass_cb.setToolTip(t("amp.screen_bypass_tip"))
        self.screen_bypass_cb.toggled.connect(self._on_setting_changed)
        feed_row = QHBoxLayout()
        feed_row.addWidget(self.screen_supply_spin)
        feed_row.addWidget(self.screen_bypass_cb)
        feed_row.addStretch(1)
        self._screen_supply_label = QLabel(t("amp.screen_supply"))
        form.addRow(self._screen_supply_label, feed_row)
        self._update_screen_feed_widgets()
        return self._screen_widget

    def _screen_resistor_kohm(self) -> float:
        """The screen resistor the current circuit works with; 0 where
        the row is not shown — a hidden field must not act."""
        return self.screen_resistor_spin.value() if self.circuit in SCREEN_RESISTOR_CIRCUITS else 0.0

    def _update_screen_feed_widgets(self) -> None:
        """What feeds the resistor and the capacitor across it mean
        something only once there is a resistor."""
        has_resistor = self.screen_resistor_spin.value() > 0.0
        for widget in (self._screen_supply_label, self.screen_supply_spin,
                       self.screen_bypass_cb):
            widget.setEnabled(has_resistor)

    def _on_screen_feed_changed(self) -> None:
        self._update_screen_feed_widgets()
        self._on_setting_changed()

    # ── Section 2: Source & Data ──────────────────────────────────

    def _build_source_section(self) -> QGroupBox:
        gb = CollapsibleGroup(t("amp.section_source"))
        gb.setToolTip(t("amp.section_source_tip"))
        layout = QFormLayout(gb)
        layout.setSpacing(4)

        self.source_combo = QComboBox()
        self.source_combo.setToolTip(t("amp.source_tip"))
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        layout.addRow(t("amp.source") + ":", self.source_combo)

        self.data_source_combo = CheckableComboBox(placeholder="")
        self.data_source_combo.setToolTip(t("amp.data_source_tip"))
        self._populate_data_source_combo()
        self.data_source_combo.selectionChanged.connect(self._on_setting_changed)
        layout.addRow(t("amp.data_source") + ":", self.data_source_combo)

        self.opt_mode_label = QLabel(t("amp.opt_mode_measurements"))
        self.opt_mode_label.setStyleSheet(STYLE_MUTED_ITALIC)
        # (in one line it pushed the fields of every section off the window)
        self.opt_mode_label.setWordWrap(True)
        self.ug2_info_label = QLabel("")
        self.ug2_info_label.setStyleSheet(STYLE_MUTED_ITALIC)
        info_row = QHBoxLayout()
        info_row.addWidget(self.opt_mode_label, 1)
        info_row.addWidget(self.ug2_info_label)
        layout.addRow("", info_row)

        self.hd_method_combo = QComboBox()
        self.hd_method_combo.addItem(t("amp.hd_auto"), HD_METHOD_AUTO)
        self.hd_method_combo.addItem(t("amp.hd_chebyshev"), HD_METHOD_CHEBYSHEV)
        self.hd_method_combo.addItem(t("amp.hd_dft"), HD_METHOD_DFT)
        self.hd_method_combo.addItem(t("amp.hd_5point"), HD_METHOD_5POINT)
        self.hd_method_combo.setToolTip(t("amp.hd_method_tip"))
        self.hd_method_combo.currentIndexChanged.connect(self._on_setting_changed)
        layout.addRow(t("amp.hd_method") + ":", self.hd_method_combo)

        self.show_hd45_cb = QCheckBox(t("amp.show_hd45"))
        self.show_hd45_cb.setChecked(False)
        self.show_hd45_cb.setToolTip(t("amp.show_hd45_tip"))
        self.show_hd45_cb.toggled.connect(self._on_setting_changed)

        self.show_gzp_cb = QCheckBox(t("amp.show_gzp"))
        self.show_gzp_cb.setChecked(False)
        self.show_gzp_cb.setToolTip(t("amp.show_gzp_tip"))
        self.show_gzp_cb.toggled.connect(self._on_setting_changed)

        cb_row = QHBoxLayout()
        cb_row.addWidget(self.show_hd45_cb)
        cb_row.addWidget(self.show_gzp_cb)
        cb_row.addStretch(1)
        layout.addRow("", cb_row)

        return gb

    # ── Section 3: Parameters ─────────────────────────────────────

    def _build_params_section(self) -> QGroupBox:
        gb = CollapsibleGroup(t("amp.section_params"))
        gb.setToolTip(t("amp.section_params_tip"))
        layout = QVBoxLayout(gb)
        layout.setSpacing(4)

        # Two-column grid: left (Ub, Ug1, Swing) + right (Ra, Pa max)
        self.ub_spin = make_double_spinbox(
            min_val=1.0, max_val=1000.0, value=250.0,
            step=10.0, suffix=" V",
            tooltip_key="amp.ub_tip",
            on_change=self._on_setting_changed,
        )

        self.ug1_spin = make_double_spinbox(
            min_val=-50.0, max_val=0.0, value=-6.0,
            step=0.5, suffix=" V",
            tooltip_key="amp.ug1_tip",
            on_change=self._on_setting_changed,
        )

        self.swing_spin = make_double_spinbox(
            min_val=0.0, max_val=SWING_MAX_V, value=0.0,
            step=0.1, suffix=" V",
            tooltip_key="amp.swing_tip",
            on_change=self._on_setting_changed,
        )

        self.pa_max_spin = make_double_spinbox(
            min_val=0.1, max_val=100.0, value=12.5,
            step=0.5, suffix=" W",
            tooltip_key="amp.pa_max_tip",
            on_change=self._on_setting_changed,
        )

        row1 = QHBoxLayout()
        row1.addWidget(QLabel(t("amp.ub")))
        row1.addWidget(self.ub_spin)
        row1.addWidget(QLabel(t("amp.ra")))
        row1.addWidget(self.ra_spin)
        layout.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel(t("amp.ug1")))
        row2.addWidget(self.ug1_spin)
        row2.addWidget(QLabel(t("amp.swing")))
        row2.addWidget(self.swing_spin)
        layout.addLayout(row2)

        row3 = QHBoxLayout()
        row3.addWidget(QLabel(t("amp.pa_max")))
        row3.addWidget(self.pa_max_spin)

        self.nfb_check = QCheckBox(t("amp.nfb_label"))
        self.nfb_check.setToolTip(t("amp.nfb_enable_tip"))
        self.nfb_check.toggled.connect(self._on_nfb_toggled)
        row3.addWidget(self.nfb_check)

        self.nfb_spin = make_double_spinbox(
            min_val=0.0, max_val=30.0, value=6.0,
            step=1.0, suffix=" dB",
            tooltip_key="amp.nfb_spin_tip",
            on_change=self._on_setting_changed,
        )
        self.nfb_spin.setEnabled(False)
        row3.addWidget(self.nfb_spin)

        layout.addLayout(row3)

        # Buttons
        btn_row = QHBoxLayout()
        self.auto_q_btn = QPushButton(t("amp.auto_q"))
        self.auto_q_btn.setToolTip(t("amp.auto_q_tip"))
        self.auto_q_btn.clicked.connect(self.auto_q_requested.emit)
        btn_row.addWidget(self.auto_q_btn)

        # its tooltip depends on the circuit: _update_circuit_widgets
        self.opt_ra_btn = QPushButton(t("amp.opt_ra"))
        self.opt_ra_btn.clicked.connect(self.ra_optimize_requested.emit)
        btn_row.addWidget(self.opt_ra_btn)

        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        return gb

    # ── the card of the tube, and what a run is asked ────────────

    def limit_fields(self) -> Tuple[QDoubleSpinBox, ...]:
        """The fields that hold limits of the card of the tube analysed."""
        return (self.pa_max_spin, *self.optimizer.supply_fields(), *self.optimizer.screen_fields())

    def card_fields(self) -> Tuple[QDoubleSpinBox, ...]:
        """The fields of the stage a card fills: its limits and the point
        the tube is specified at."""
        return self.limit_fields() + (self.ub_spin, self.ra_spin, self.ug1_spin)

    def take_the_card(self, lamp: LampConfig) -> None:
        """The card of the tube analysed: the limits that have no field here
        (its screen dissipation, the voltage of its anode), and the ranges of
        the optimizer within them."""
        self._pg2_max_w = lamp.pig2_max or 0.0
        self._ua_max_v = lamp.ua_max_limit or 0.0
        self.optimizer.take_the_card(lamp)

    def optimizer_constraints(self) -> "OptimizerConstraints":
        """What a run of the optimizer is asked: the stage of the panel, and
        what its section and the sweeps of the windings add. A field that the
        current circuit does not show must not act: no windings without a
        transformer, no sweeps outside push-pull. Neither does one that is
        greyed out: no settings of a screen for a tube that has none."""
        from lm19.optimizer import OptimizerConstraints

        circuit, has_screen = self.circuit, self._stage_has_screen
        winding = self.windings.cathode_winding()
        cathode_winding = winding.gamma if winding is not None else 0.0
        pp_raa = self.pp_raa_spin.value()
        if circuit == CIRCUIT_PP and cathode_winding > 0.0:
            # the field may hold the whole winding — hand on the anode's
            pp_raa = winding.load_anode_kohm
        load = self.windings.load_field
        return OptimizerConstraints(
            pa_max_w=self.pa_max_spin.value(),
            pg2_max_w=self._pg2_max_w,
            ua_max_v=self._ua_max_v,
            hd_method=self.hd_method_combo.currentData() or HD_METHOD_5POINT,
            circuit=circuit,
            ra_dc=self.xfmr_ra_dc_spin.value(),
            cf_rk=self.cf_rk_spin.value(),
            cf_rl=self.cf_rl_spin.value(),
            pp_raa=pp_raa,
            pp_ra_dc=self.pp_ra_dc_spin.value(),
            ug1_range=(self.ug1_spin.minimum(), self.ug1_spin.maximum()),
            ra_range=(_OPT_RA_MIN_KOHM,
                      min(max(load.value() * _OPT_RA_SPAN_FACTOR, _OPT_RA_MAX_FLOOR_KOHM),
                          load.maximum())),
            fields=self.stage_fields(),
            ul_tap_manual=self.windings.screen_tap() if has_screen else 0.0,
            cathode_winding=cathode_winding,
            screen_resistor=self._screen_resistor_kohm() if has_screen else 0.0,
            **self.optimizer.asked(),
            **self.sweeps.asked(is_pair=circuit == CIRCUIT_PP, has_screen=has_screen),
        )

    def stage_fields(self) -> StageFields:
        """What the fields a stage is applied to hold of it: what the
        optimizer offers is what the panel then computes."""
        load = self.windings.load_field
        return StageFields(
            ub=self.ub_spin.decimals(), ug1=self.ug1_spin.decimals(),
            ug2=_SCREEN_LEVEL_DECIMALS, load=load.decimals(),
            swing=self.swing_spin.decimals(),
            winding=self.windings.cathode_winding_spin.decimals(),
            load_most=load.maximum(), form=self.windings.form)

    def hold_bias_levels(self, lowest: float, highest: float) -> None:
        """Make the bias field hold every grid level of the data on the
        plots. The limits it is built with are those of the tubes the
        tester drives; a scan brought from elsewhere goes far below
        them, and its bias could not be entered or applied. The range
        only widens: narrowing it would clamp a bias already entered."""
        spin = self.ug1_spin
        spin.setRange(min(spin.minimum(), float(math.floor(lowest))),
                      max(spin.maximum(), float(math.ceil(highest))))

    def set_ug2_display(self, ug2: Optional[float]) -> None:
        """Update Ug2 info label in Source & Data section."""
        if ug2 is not None and ug2 > 0:
            self.ug2_info_label.setText(f"Ug2={ug2:.0f}V")
        else:
            self.ug2_info_label.setText("")

    def set_optimizer_mode(self, key: str, *, screen_range_off: str = "",
                           **values: str) -> None:
        """Say what a run started now would be computed on (``key`` —
        the text of the mode line, ``values`` — what it names, the
        screen voltage of the run; the window decides, by the rule the
        run itself goes by). ``screen_range_off`` — why such a run leaves the
        range of the screen alone (the key of the tooltip its fields are
        greyed out with); "" — it sweeps the range."""
        self.opt_mode_label.setText(t(key, **values))
        self.optimizer.leave_the_screen_range(screen_range_off)

    def set_stage_has_screen(self, has_screen: bool, why_not: str = "amp.no_screen_tip") -> None:
        """Enable the settings of a screen grid for a tube that has one of its
        own. For a triode, and for a pentode measured as one, they change
        nothing in the analysis: they are greyed out and their tooltips say why
        (*why_not*, the key of it) — a field that takes a value and silently
        ignores it reads as a setting that acts."""
        for widget in self._screen_settings():
            if widget not in self._screen_tips:
                self._screen_tips[widget] = widget.toolTip()
            widget.setToolTip(self._screen_tips[widget] if has_screen else t(why_not))
        # the container of the resistor rows keeps the enabled states
        # its own logic gives the fields inside it
        for widget in (self._screen_widget, self.windings.ul_tap_spin, *self.sweeps.fields_of_the_taps()):
            widget.setEnabled(has_screen)
        self._stage_has_screen = has_screen
        self.optimizer.set_has_screen(has_screen)

    def _screen_settings(self) -> List[QWidget]:
        """Every control that sets something of the screen grid."""
        return [self.windings.ul_tap_spin, self.screen_resistor_spin,
                self.screen_supply_spin, self.screen_bypass_cb,
                *self.sweeps.fields_of_the_taps(), *self.optimizer.screen_fields()]

    # ── Section 5: Results ────────────────────────────────────────

    def _build_results_section(self) -> QGroupBox:
        gb = CollapsibleGroup(t("amp.section_results"))
        gb.setToolTip(t("amp.section_results_tip"))
        layout = QVBoxLayout(gb)
        layout.setContentsMargins(2, 2, 2, 2)

        self.results_label = QLabel(t("amp.no_data"))
        self.results_label.setWordWrap(True)
        self.results_label.setTextFormat(Qt.TextFormat.RichText)
        self.results_label.setStyleSheet(STYLE_RESULTS_LABEL)
        self.results_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )

        scroll = QScrollArea()
        scroll.setWidget(self.results_label)
        scroll.setWidgetResizable(True)
        scroll.setMinimumHeight(RESULTS_MIN_HEIGHT)
        scroll.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(scroll)

        self.export_pdf_btn = QPushButton(t("report.Amp_export_btn"))
        self.export_pdf_btn.setToolTip(t("report.Tip_amp_export"))
        self.export_pdf_btn.clicked.connect(self.export_pdf_requested)
        layout.addWidget(self.export_pdf_btn)

        verify_row = QHBoxLayout()
        self.verify_btn = QPushButton(t("report.Verify_btn"))
        self.verify_btn.setToolTip(t("report.Tip_verify_btn"))
        self.verify_btn.clicked.connect(self.verify_requested)
        verify_row.addWidget(self.verify_btn)
        self.verify_cancel_btn = QPushButton(t("report.Verify_cancel_btn"))
        self.verify_cancel_btn.setToolTip(t("report.Tip_verify_cancel"))
        self.verify_cancel_btn.setEnabled(False)
        self.verify_cancel_btn.clicked.connect(self.verify_cancel_requested)
        verify_row.addWidget(self.verify_cancel_btn)
        self.verify_fitter_combo = QComboBox()
        self.verify_fitter_combo.setToolTip(t("report.Tip_verify_fitter"))
        self.verify_fitter_combo.addItem(t("report.Verify_fitter_auto"), "")
        # same fitter registry the SPICE-export dialog offers
        from app.export_manager import SPICE_MODEL_CHOICES
        for key, label in SPICE_MODEL_CHOICES:
            self.verify_fitter_combo.addItem(label, key)
        verify_row.addWidget(self.verify_fitter_combo)
        verify_row.addStretch(1)
        layout.addLayout(verify_row)

        # run options on their own row — the buttons row is crowded
        verify_opts_row = QHBoxLayout()
        self.verify_sweep_cb = QCheckBox(t("report.Verify_sweep_cb"))
        self.verify_sweep_cb.setToolTip(t("report.Tip_verify_sweep"))
        verify_opts_row.addWidget(self.verify_sweep_cb)
        self.verify_imd_cb = QCheckBox(t("report.Verify_imd_cb"))
        self.verify_imd_cb.setToolTip(t("report.Tip_verify_imd"))
        verify_opts_row.addWidget(self.verify_imd_cb)
        verify_opts_row.addStretch(1)
        layout.addLayout(verify_opts_row)

        self.verify_status_label = QLabel("")
        self.verify_status_label.setWordWrap(True)
        self.verify_status_label.setTextFormat(Qt.TextFormat.RichText)
        self.verify_status_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.verify_status_label)

        return gb

    # ── Public API ────────────────────────────────────────────────

    def connect_params_changed(self, slot: Callable[..., None]) -> None:
        """Working-line live-layer subscription: controls that affect
        params_snapshot() trigger the slot; debounce is on the
        listener side (WorkingLineController)."""
        for w in (self.ub_spin, self.ra_spin, self.ug1_spin,
                  self.swing_spin, self.xfmr_ra_dc_spin,
                  self.cf_rk_spin, self.cf_rl_spin,
                  self.pp_raa_spin, self.pp_ra_dc_spin,
                  self.windings.ul_tap_spin, self.windings.cathode_winding_spin,
                  self.screen_resistor_spin, self.screen_supply_spin,
                  self.pa_max_spin):
            w.valueChanged.connect(slot)
        for c in (self.circuit_combo, self.hd_method_combo,
                  self.source_combo, self.pp_tube_b_combo,
                  self.windings.cathode_form_combo):
            c.currentIndexChanged.connect(slot)
        # Changing the series (source_combo), the source set
        # (data_source_combo) and the matched/mismatched pair ALSO
        # changes params_snapshot — without these connects the live
        # line kept stale data (found by the call-site != function
        # checklist).
        self.data_source_combo.selectionChanged.connect(slot)
        self.pp_matched_check.toggled.connect(slot)
        self.screen_bypass_cb.toggled.connect(slot)

    def params_snapshot(self) -> AmpParams:
        """Read all controls into an AmpParams dataclass."""
        circuit = self.circuit
        swing = self.swing_spin.value()

        # Data source → sources list
        sources = self._selected_sources()

        # HD method
        hd_method = self.hd_method_combo.currentData() or HD_METHOD_AUTO

        # Series ID
        series_id = self.source_combo.currentData()

        # NFB: computed around a single-ended stage; elsewhere its
        # controls are greyed out, and a field that does not act hands
        # on nothing
        nfb_db = (self.nfb_spin.value()
                  if self.nfb_check.isChecked() and circuit in NFB_CIRCUITS
                  else None)

        # Windings of the output transformer (0 = none). The fields hold
        # what a datasheet prints; the engine takes turns relative to the
        # anode winding and the impedance of the anode winding.
        ra = self.ra_spin.value()
        pp_raa = self.pp_raa_spin.value()
        cathode_winding = None
        winding = self.windings.cathode_winding()
        if winding is not None and winding.gamma > 0.0:
            cathode_winding = winding.gamma
            if circuit == CIRCUIT_PP:
                pp_raa = winding.load_anode_kohm
            else:
                ra = winding.load_anode_kohm

        # Resistor in series with the screen (0 = none): what feeds it
        # and the capacitor across it mean something only with one.
        screen_resistor = self._screen_resistor_kohm() or None
        screen_supply = None
        screen_bypass = False
        if screen_resistor is not None:
            screen_supply = self.screen_supply_spin.value() or None
            screen_bypass = self.screen_bypass_cb.isChecked()

        # PP Tube B
        pp_tube_b_sid = None
        if not self.pp_matched_check.isChecked():
            pp_tube_b_sid = self.pp_tube_b_combo.currentData()

        return AmpParams(
            ub=self.ub_spin.value(),
            ra=ra,
            ug1_bias=self.ug1_spin.value(),
            half_swing=swing if swing > 0 else None,
            circuit=circuit,
            pa_max=self.pa_max_spin.value(),
            pg2_max=self._pg2_max_w,
            sources=sources,
            hd_method=hd_method,
            series_id=series_id,
            nfb_db=nfb_db,
            ul_tap=self.windings.screen_tap() or None,
            cathode_winding=cathode_winding,
            screen_resistor=screen_resistor,
            screen_supply=screen_supply,
            screen_bypass=screen_bypass,
            ra_dc=self.xfmr_ra_dc_spin.value(),
            cf_rk=self.cf_rk_spin.value(),
            cf_rl=self.cf_rl_spin.value(),
            pp_raa=pp_raa,
            pp_ra_dc=self.pp_ra_dc_spin.value(),
            pp_matched=self.pp_matched_check.isChecked(),
            pp_tube_b_sid=pp_tube_b_sid,
            show_hd45=self.show_hd45_cb.isChecked(),
            show_gzp=self.show_gzp_cb.isChecked(),
            **self._sweeps(),
        )

    def show_results(self, html: str) -> None:
        """Display results HTML in the results label."""
        self.results_label.setText(html)

    def show_verify_results(self, html: str) -> None:
        """Display the LTspice-verification comparison table."""
        self.verify_status_label.setText(html)

    def set_verify_running(self, running: bool) -> None:
        """Toggle the verify/cancel buttons for a worker run."""
        self.verify_btn.setEnabled(not running)
        self.verify_cancel_btn.setEnabled(running)

    def set_series_items(
        self, labels: Dict[int, str], *, current_sid: Optional[int] = None,
        contents: Optional[Mapping[int, object]] = None,
        fitted_to: Optional[Mapping[int, int]] = None,
    ) -> None:
        """Fill the lists of the series on the plots: the one analysed and
        the second tube of a pair. ``contents`` — what each series holds:
        by it the second tube is found again under another number, and not
        taken for the measurement that got its number (without it a series
        is told by its number). ``fitted_to`` — for a model fitted to a
        series, that series: the two are one tube."""
        self._series = dict(labels)
        self._series_contents = contents or {}
        self._fitted_to = fitted_to or {}
        self._block_signals = True
        current_sid = self._source_of_the_scan.series_of(current_sid, labels)
        self.source_combo.clear()
        for sid, label in labels.items():
            self.source_combo.addItem(label, sid)
        if current_sid is not None:
            idx = self.source_combo.findData(current_sid)
            if idx >= 0:
                self.source_combo.setCurrentIndex(idx)
        self._fill_the_second_tubes()
        self._block_signals = False

    def _fill_the_second_tubes(self) -> None:
        """The list of the second tube of a pair: every series but those of
        the tube analysed — it makes no pair with itself, nor with a model
        of itself. The one the user chose stays chosen while it is among
        them. Gone, it leaves none chosen: which tube stands in the pair
        only the user says."""
        combo = self.pp_tube_b_combo
        chosen = (None if combo.currentIndex() < 0
                  else (combo.currentData(_CONTENTS_ROLE), combo.currentData()))
        analysed = self.selected_series_id()
        analysed = self._fitted_to.get(analysed, analysed)
        combo.clear()
        for sid, label in self._series.items():
            if self._fitted_to.get(sid, sid) != analysed:
                combo.addItem(label, sid)
                combo.setItemData(combo.count() - 1,
                                  self._series_contents.get(sid, sid),
                                  _CONTENTS_ROLE)
        # (two series that hold the same are told apart by their numbers)
        same = [] if chosen is None else [
            index for index in range(combo.count())
            if combo.itemData(index, _CONTENTS_ROLE) == chosen[0]]
        combo.setCurrentIndex(next(
            (index for index in same if combo.itemData(index) == chosen[1]),
            same[0] if same else -1))

    def waits_for_the_scan(self) -> bool:
        """The stage stands on a measurement in the place of a scan that has
        no curve yet (:class:`StandsOnTheScan`)."""
        return self._source_of_the_scan.waits

    def set_available_models(self, model_labels: Dict[str, str]) -> None:
        """Update data source combo with available models.

        Args:
            model_labels: {source_key: display_label}, e.g.
                          {"koren": "Koren fit", "dempwolf": "Dempwolf fit"}
        """
        self._populate_data_source_combo(model_labels)

    def selected_series_id(self) -> Optional[int]:
        """Return currently selected measurement series ID."""
        return self.source_combo.currentData()

    # ── Internal ──────────────────────────────────────────────────

    def _populate_data_source_combo(
        self, model_labels: Optional[Dict[str, str]] = None,
    ) -> None:
        """Rebuild data_source_combo items as CheckableComboBox.

        New items are checked by default. Previously unchecked items
        stay unchecked.
        """
        # Remember which keys were explicitly unchecked
        prev_unchecked: set = set()
        if self.data_source_combo.model().rowCount() > 0:
            all_keys = set()
            checked = set(self.data_source_combo.checked_keys())
            for row in range(self.data_source_combo.model().rowCount()):
                item = self.data_source_combo.model().item(row)
                all_keys.add(item.data(Qt.ItemDataRole.UserRole))
            prev_unchecked = all_keys - checked

        items = [(SOURCE_MEASUREMENTS, t("amp.source_measurements"))]
        if model_labels:
            for key, label in model_labels.items():
                items.append((key, label))

        # Check all except previously unchecked
        checked_keys = [key for key, _ in items if key not in prev_unchecked]
        self.data_source_combo.set_string_items(items, checked_keys=checked_keys)

    def _selected_sources(self) -> List[str]:
        """Return selected data source(s) as list."""
        keys = self.data_source_combo.checked_keys()
        return keys if keys else [SOURCE_MEASUREMENTS]

    def _on_source_changed(self) -> None:
        """The user has another series analysed: it is no second tube of
        its own, and the plots go over to its tube."""
        if self._block_signals:
            return
        self._source_of_the_scan.chosen()
        self._block_signals = True
        self._fill_the_second_tubes()
        self._block_signals = False
        self.source_chosen.emit(self.selected_series_id() or 0)
        self._on_setting_changed()

    def _on_circuit_changed(self) -> None:
        self._update_circuit_widgets()
        self._on_setting_changed()

    def _update_circuit_widgets(self) -> None:
        """Show, hide and grey out what the circuit governs."""
        circuit = self.circuit
        self._xfmr_widget.setVisible(circuit == CIRCUIT_SE_XFMR)
        self._cf_widget.setVisible(circuit == CIRCUIT_CF)
        self._pp_widget.setVisible(circuit == CIRCUIT_PP)
        self.windings.set_circuit(circuit)
        self._screen_widget.setVisible(circuit in SCREEN_RESISTOR_CIRCUITS)
        self._pp_tail_widget.setVisible(circuit == CIRCUIT_PP)
        # the anode load of a single tube: a pair and a follower have
        # load fields of their own, and a field that does not act says so
        own_load = circuit in _OWN_LOAD_CIRCUITS
        self.ra_spin.setEnabled(not own_load)
        self.ra_spin.setToolTip(
            t("amp.ra_not_used_tip" if own_load else "amp.ra_tip"))
        reason = OPT_RA_UNAVAILABLE_TIPS.get(circuit)
        self.opt_ra_btn.setEnabled(reason is None)
        self.opt_ra_btn.setToolTip(t(reason) if reason else self._opt_ra_tip())
        self.optimizer.set_circuit(circuit)
        self._update_feedback_controls()

    def _on_load_changed(self) -> None:
        """The load field changed: in the ohmic and share-of-total forms
        the winding is read against it."""
        self.windings.tell_the_other_forms()
        self._on_setting_changed()

    def set_stage_load(self, load_anode_kohm: float, cathode_winding: Optional[float] = None) -> None:
        """Put a load, given as the impedance of the anode winding, on the
        stage (see ``WindingFields.set_load``)."""
        self.windings.set_load(load_anode_kohm, cathode_winding)

    def holds_point(self, point: "OptPoint", run: "OptimizerConstraints") -> bool:
        """Whether the stage on the panel is the operating point ``point``
        the optimizer found in ``run``: the circuit of the run with the
        resistances it was given, and all the point itself is given by, as
        closely as the fields keep it. A resistor in series with the screen
        makes another stage: the optimizer computes none. (The screen
        voltage is for the window to compare: its level is chosen on the
        plots.)"""
        circuit = self.circuit
        if circuit != run.circuit or self._screen_resistor_kohm():
            return False
        held = [(self.ub_spin, point.ub), (self.ug1_spin, point.ug1),
                (self.swing_spin, point.half_swing), *self.windings.places_of(point)]
        given = {CIRCUIT_SE_XFMR: (self.xfmr_ra_dc_spin, run.ra_dc),
                 CIRCUIT_CF: (self.cf_rk_spin, run.cf_rk),
                 CIRCUIT_PP: (self.pp_ra_dc_spin, run.pp_ra_dc)}.get(circuit)
        if given is not None:
            held.append(given)
        return all(_stands_at(field, value) for field, value in held)

    def _on_pp_matched_toggled(self, checked: bool) -> None:
        self._pp_tube_b_label.setVisible(not checked)
        self.pp_tube_b_combo.setVisible(not checked)
        self._on_setting_changed()

    def _on_nfb_toggled(self, checked: bool) -> None:
        self._update_feedback_controls()
        self._on_setting_changed()

    def _update_feedback_controls(self) -> None:
        """Global feedback is computed around a single-ended stage. For
        a pair and a cathode follower its controls are greyed out and
        say so: a depth that took a value and changed nothing read as a
        setting that acts."""
        computed = self.circuit in NFB_CIRCUITS
        self.nfb_check.setEnabled(computed)
        self.nfb_check.setToolTip(t(
            "amp.nfb_enable_tip" if computed else "amp.nfb_not_computed_tip"))
        self.nfb_spin.setEnabled(computed and self.nfb_check.isChecked())
        self.nfb_spin.setToolTip(t(
            "amp.nfb_spin_tip" if computed else "amp.nfb_not_computed_tip"))

    def _on_setting_changed(self) -> None:
        if not self._block_signals:
            self.settings_changed.emit()

    @contextmanager
    def untold(self) -> Iterator[None]:
        """The change is not told: by a tool that sets many fields and has the
        stage analysed itself when they are all set."""
        with QSignalBlocker(self):
            yield

    @contextmanager
    def _as_one_change(self) -> Iterator[None]:
        """Fields written together are one change of the stage: it is told
        once, after the last of them."""
        was_blocked, self._block_signals = self._block_signals, True
        try:
            yield
        finally:
            self._block_signals = was_blocked
        self._on_setting_changed()
